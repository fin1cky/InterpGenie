#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seeds(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def parse_csv_ints(value):
	return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_strings(value):
	return [part.strip() for part in value.split(",") if part.strip()]


def load_splits(path):
	df = pd.read_csv(path)
	required = {"protein_id", "split"}
	if not required.issubset(df.columns):
		raise ValueError(f"{path} must contain columns: {sorted(required)}")
	if df["protein_id"].duplicated().any():
		dupes = df.loc[df["protein_id"].duplicated(), "protein_id"].tolist()
		raise ValueError(f"Duplicate protein IDs in split file: {dupes[:10]}")

	valid_splits = {"train", "val", "test"}
	observed = set(df["split"])
	if not observed.issubset(valid_splits):
		raise ValueError(f"Unexpected split values: {sorted(observed - valid_splits)}")

	split_sets = {
		name: set(df.loc[df["split"] == name, "protein_id"].astype(str))
		for name in ("train", "val", "test")
	}
	if split_sets["train"] & split_sets["val"]:
		raise ValueError("train and val protein IDs overlap")
	if split_sets["train"] & split_sets["test"]:
		raise ValueError("train and test protein IDs overlap")
	if split_sets["val"] & split_sets["test"]:
		raise ValueError("val and test protein IDs overlap")

	return {
		name: sorted(split_sets[name])
		for name in ("train", "val", "test")
	}


def repr_path(repr_dir, protein_id, timestep, repr_type, seed):
	return repr_dir / protein_id / f"t{timestep}_s{seed}_{repr_type}.pt"


def infer_timesteps(repr_dir, protein_ids, repr_type, seed):
	timesteps = set()
	for protein_id in protein_ids:
		protein_dir = repr_dir / protein_id
		if not protein_dir.exists():
			continue
		suffix = f"_s{seed}_{repr_type}.pt"
		for path in protein_dir.glob(f"t*{suffix}"):
			name = path.name
			timesteps.add(int(name[1 : -len(suffix)]))
	if not timesteps:
		raise ValueError(f"No representation files found for repr_type={repr_type} seed={seed}")
	return sorted(timesteps, reverse=True)


def load_tensor(path):
	if not path.exists():
		raise FileNotFoundError(path)
	return torch.load(path, map_location="cpu", weights_only=True)


def load_ss_labels(label_dir, protein_id):
	path = label_dir / protein_id / "ss_labels.pt"
	y = load_tensor(path).long()
	if y.ndim != 1:
		raise ValueError(f"{protein_id}: expected ss_labels.pt shape [N], got {tuple(y.shape)}")
	return y


def verify_repr_files(repr_dir, split_proteins, timesteps, repr_type, seed):
	example = None
	for timestep in timesteps:
		for protein_ids in split_proteins.values():
			for protein_id in protein_ids:
				path = repr_path(repr_dir, protein_id, timestep, repr_type, seed)
				if not path.exists():
					raise FileNotFoundError(path)
				if example is None:
					example = path
	if example is None:
		raise ValueError("No representation files to verify")
	tensor = load_tensor(example)
	if tensor.ndim != 2:
		raise ValueError(f"{example}: expected single tensor [N, D], got {tuple(tensor.shape)}")
	return int(tensor.shape[-1])


def load_split_dataset(repr_dir, protein_ids, timestep, repr_type, seed, label_dir):
	features = []
	labels = []
	n_residues = 0
	for protein_id in protein_ids:
		x = load_tensor(repr_path(repr_dir, protein_id, timestep, repr_type, seed)).float()
		y = load_ss_labels(label_dir, protein_id)
		if x.ndim != 2:
			raise ValueError(f"{protein_id}: expected single tensor [N, D], got {tuple(x.shape)}")
		if x.shape[0] != y.shape[0]:
			raise ValueError(
				f"{protein_id}: representation length {x.shape[0]} != ss label length {y.shape[0]}"
			)
		features.append(x)
		labels.append(y)
		n_residues += int(y.numel())
	if not features:
		raise ValueError(f"No proteins loaded for timestep={timestep} repr_type={repr_type}")
	return {
		"X": torch.cat(features, dim=0),
		"y": torch.cat(labels, dim=0),
		"n_proteins": len(protein_ids),
		"n_residues": n_residues,
	}


def standardize(train_x, val_x, test_x):
	mean = train_x.mean(dim=0, keepdim=True)
	std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
	return (train_x - mean) / std, (val_x - mean) / std, (test_x - mean) / std, mean, std


def make_loader(x, y, batch_size, seed):
	generator = torch.Generator()
	generator.manual_seed(seed)
	dataset = TensorDataset(x.float(), y.long())
	return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)


def predict_logits(model, x, device, batch_size):
	model.eval()
	outputs = []
	loader = DataLoader(TensorDataset(x.float()), batch_size=batch_size)
	with torch.no_grad():
		for (xb,) in loader:
			outputs.append(model(xb.to(device)).detach().cpu())
	return torch.cat(outputs, dim=0).numpy()


def class_weights(train_y):
	counts = torch.bincount(train_y, minlength=3).float()
	weights = counts.sum() / counts.clamp_min(1.0)
	weights = weights / weights.mean()
	return weights


def train_once(train_x, train_y, val_x, val_y, d_single, weights, args, batch_size):
	device = torch.device(args.device)
	model = nn.Linear(d_single, 3).to(device)
	loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
	train_loader = make_loader(train_x, train_y, batch_size, args.seed)

	best_state = None
	best_epoch = 0
	best_macro_f1 = -np.inf
	patience_left = args.patience

	for epoch in range(1, args.epochs + 1):
		model.train()
		total_loss = 0.0
		total_seen = 0
		for xb, yb in train_loader:
			xb = xb.to(device)
			yb = yb.to(device)
			optimizer.zero_grad(set_to_none=True)
			logits = model(xb)
			loss = loss_fn(logits, yb)
			loss.backward()
			optimizer.step()
			total_loss += float(loss.detach().cpu()) * int(yb.numel())
			total_seen += int(yb.numel())

		val_logits = predict_logits(model, val_x, device, args.eval_batch_size)
		val_pred = val_logits.argmax(axis=1)
		val_macro_f1 = float(f1_score(val_y.numpy(), val_pred, average="macro"))
		train_loss = total_loss / max(total_seen, 1)
		print(f"epoch={epoch} train_loss={train_loss:.6f} val_macro_f1={val_macro_f1:.6f}", flush=True)

		if val_macro_f1 > best_macro_f1:
			best_macro_f1 = val_macro_f1
			best_epoch = epoch
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			patience_left = args.patience
		else:
			patience_left -= 1
			if patience_left <= 0:
				break

	if best_state is not None:
		model.load_state_dict(best_state)
	return model, best_epoch


def train_with_oom_fallback(train_x, train_y, val_x, val_y, d_single, weights, args):
	try:
		return train_once(train_x, train_y, val_x, val_y, d_single, weights, args, args.batch_size)
	except RuntimeError as exc:
		message = str(exc).lower()
		if "out of memory" not in message or args.batch_size <= args.oom_batch_size:
			raise
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		print(
			f"OOM with batch_size={args.batch_size}; retrying from scratch with "
			f"batch_size={args.oom_batch_size}",
			flush=True,
		)
		return train_once(train_x, train_y, val_x, val_y, d_single, weights, args, args.oom_batch_size)


def split_metrics(split_name, y, pred, n_residues, n_proteins, best_epoch):
	rows = {
		"split": split_name,
		"accuracy": float(accuracy_score(y, pred)),
		"macro_f1": float(f1_score(y, pred, average="macro")),
		"class_0_f1": float(f1_score(y, pred, labels=[0], average="macro", zero_division=0)),
		"class_1_f1": float(f1_score(y, pred, labels=[1], average="macro", zero_division=0)),
		"class_2_f1": float(f1_score(y, pred, labels=[2], average="macro", zero_division=0)),
		"n_residues": int(n_residues),
		"n_proteins": int(n_proteins),
		"best_epoch": int(best_epoch),
	}
	return rows


def save_probe(path, model, repr_type, timestep, d_single, mean, std, weights, best_epoch, args):
	torch.save(
		{
			"state_dict": model.state_dict(),
			"repr_type": repr_type,
			"timestep": timestep,
			"seed": args.seed,
			"noise_seed": args.noise_seed,
			"d_single": d_single,
			"mean": mean.squeeze(0),
			"std": std.squeeze(0),
			"class_weights": weights.cpu(),
			"best_epoch": int(best_epoch),
		},
		path,
	)


def majority_baseline_rows(split_proteins, label_dir, timesteps):
	per_split_labels = {}
	for split_name, protein_ids in split_proteins.items():
		labels = [load_ss_labels(label_dir, protein_id) for protein_id in protein_ids]
		per_split_labels[split_name] = torch.cat(labels, dim=0)
	train_labels = per_split_labels["train"]
	majority = int(torch.bincount(train_labels, minlength=3).argmax().item())

	rows = []
	for timestep in timesteps:
		for split_name, labels in per_split_labels.items():
			pred = np.full(labels.numel(), majority)
			y = labels.numpy()
			row = split_metrics(split_name, y, pred, labels.numel(), len(split_proteins[split_name]), 0)
			row.update({"repr_type": "majority", "timestep": timestep})
			rows.append(row)
	return rows


def run_probe_for_timestep(args, split_proteins, repr_type, timestep, d_single):
	print(f"Loading {repr_type} timestep={timestep}", flush=True)
	train = load_split_dataset(args.repr_dir, split_proteins["train"], timestep, repr_type, args.noise_seed, args.label_dir)
	val = load_split_dataset(args.repr_dir, split_proteins["val"], timestep, repr_type, args.noise_seed, args.label_dir)
	test = load_split_dataset(args.repr_dir, split_proteins["test"], timestep, repr_type, args.noise_seed, args.label_dir)

	weights = class_weights(train["y"])
	train["X"], val["X"], test["X"], mean, std = standardize(train["X"], val["X"], test["X"])
	print(
		f"Training {repr_type} timestep={timestep} "
		f"train_residues={train['n_residues']} val_residues={val['n_residues']} test_residues={test['n_residues']}",
		flush=True,
	)

	model, best_epoch = train_with_oom_fallback(
		train["X"],
		train["y"],
		val["X"],
		val["y"],
		d_single,
		weights,
		args,
	)

	device = torch.device(args.device)
	rows = []
	for split_name, data in (("train", train), ("val", val), ("test", test)):
		logits = predict_logits(model, data["X"], device, args.eval_batch_size)
		pred = logits.argmax(axis=1)
		row = split_metrics(
			split_name,
			data["y"].numpy(),
			pred,
			data["n_residues"],
			data["n_proteins"],
			best_epoch,
		)
		row.update({"repr_type": repr_type, "timestep": timestep})
		rows.append(row)

	probe_path = args.outdir / f"probe_{repr_type}_t{timestep}.pt"
	save_probe(probe_path, model.cpu(), repr_type, timestep, d_single, mean, std, weights, best_epoch, args)
	print(f"Wrote {probe_path}", flush=True)
	return rows


def run(args):
	args.outdir.mkdir(parents=True, exist_ok=True)
	if args.device == "cuda" and not torch.cuda.is_available():
		args.device = "cpu"
		print("CUDA unavailable; using CPU.", flush=True)

	split_proteins = load_splits(args.split_file)
	all_proteins = sorted(set().union(*split_proteins.values()))
	timesteps = parse_csv_ints(args.timesteps) if args.timesteps else infer_timesteps(
		args.repr_dir,
		all_proteins,
		"single_final",
		args.noise_seed,
	)

	all_rows = majority_baseline_rows(split_proteins, args.label_dir, timesteps)
	for repr_type in parse_csv_strings(args.repr_type):
		d_single = verify_repr_files(args.repr_dir, split_proteins, timesteps, repr_type, args.noise_seed)
		print(f"Verified D_single={d_single} for repr_type={repr_type}", flush=True)
		for timestep in timesteps:
			rows = run_probe_for_timestep(args, split_proteins, repr_type, timestep, d_single)
			all_rows.extend(rows)
			metrics = pd.DataFrame(all_rows)
			cols = [
				"repr_type",
				"timestep",
				"split",
				"macro_f1",
				"accuracy",
				"class_0_f1",
				"class_1_f1",
				"class_2_f1",
				"n_residues",
				"n_proteins",
				"best_epoch",
			]
			metrics[cols].to_csv(args.outdir / "metrics.csv", index=False)
			print(f"Updated {args.outdir / 'metrics.csv'}", flush=True)


def main():
	parser = argparse.ArgumentParser(description="Train secondary-structure probes on Genie 2 single representations.")
	parser.add_argument("--repr-dir", type=Path, required=True)
	parser.add_argument("--split-file", type=Path, required=True)
	parser.add_argument("--label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument("--outdir", type=Path, required=True)
	parser.add_argument("--repr-type", default="single_initial,single_final")
	parser.add_argument("--timesteps", default="")
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--epochs", type=int, default=50)
	parser.add_argument("--patience", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--oom-batch-size", type=int, default=2048)
	parser.add_argument("--eval-batch-size", type=int, default=65536)
	args = parser.parse_args()

	set_seeds(args.seed)
	run(args)


if __name__ == "__main__":
	main()
