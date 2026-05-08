#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


CONTACT_THRESHOLD_A = 8.0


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


def load_coords(label_dir, protein_id):
	path = label_dir / protein_id / "coords_clean.pt"
	coords = load_tensor(path).float()
	if coords.ndim != 2 or coords.shape[1] != 3:
		raise ValueError(f"{protein_id}: expected coords_clean.pt shape [N, 3], got {tuple(coords.shape)}")
	return coords


def valid_contact_pairs(coords, seq_sep):
	n = coords.shape[0]
	idx = torch.arange(n)
	valid = (idx[:, None] < idx[None, :]) & ((idx[:, None] - idx[None, :]).abs() >= seq_sep)
	pairs = torch.nonzero(valid, as_tuple=False)
	dist = torch.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], dim=-1)
	labels = (dist < CONTACT_THRESHOLD_A).long()
	return pairs, labels


class ContactLabelCache:
	def __init__(self, label_dir, seq_sep):
		self.label_dir = label_dir
		self.seq_sep = seq_sep
		self._cache = {}

	def get(self, protein_id):
		if protein_id not in self._cache:
			coords = load_coords(self.label_dir, protein_id)
			pairs, labels = valid_contact_pairs(coords, self.seq_sep)
			self._cache[protein_id] = {
				"length": int(coords.shape[0]),
				"pairs": pairs,
				"labels": labels,
			}
		return self._cache[protein_id]


def compute_train_pos_weight(train_proteins, label_cache):
	n_pos = 0
	n_neg = 0
	for protein_id in train_proteins:
		labels = label_cache.get(protein_id)["labels"]
		pos = int(labels.sum().item())
		n_pos += pos
		n_neg += int(labels.numel()) - pos
	if n_pos == 0:
		raise ValueError("No positive contacts in the training split")
	return n_neg / n_pos, n_pos, n_neg


def verify_repr_files(repr_dir, split_proteins, timesteps, repr_type, seed):
	example = None
	for timestep in timesteps:
		for split, protein_ids in split_proteins.items():
			for protein_id in protein_ids:
				path = repr_path(repr_dir, protein_id, timestep, repr_type, seed)
				if not path.exists():
					raise FileNotFoundError(path)
				if example is None:
					example = path
	if example is None:
		raise ValueError("No representation files to verify")
	tensor = load_tensor(example)
	if tensor.ndim != 3:
		raise ValueError(f"{example}: expected pair tensor [N, N, D], got {tuple(tensor.shape)}")
	if tensor.shape[0] != tensor.shape[1]:
		raise ValueError(f"{example}: first two dimensions must match, got {tuple(tensor.shape)}")
	return int(tensor.shape[-1])


def load_split_dataset(repr_dir, protein_ids, timestep, repr_type, seed, label_cache):
	features = []
	labels = []
	protein_slices = {}
	start = 0
	d_pair = None

	for protein_id in protein_ids:
		pair_tensor = load_tensor(repr_path(repr_dir, protein_id, timestep, repr_type, seed)).float()
		if pair_tensor.ndim != 3 or pair_tensor.shape[0] != pair_tensor.shape[1]:
			raise ValueError(f"{protein_id}: expected pair tensor [N, N, D], got {tuple(pair_tensor.shape)}")
		if d_pair is None:
			d_pair = int(pair_tensor.shape[-1])
		elif d_pair != int(pair_tensor.shape[-1]):
			raise ValueError(f"{protein_id}: D_pair changed from {d_pair} to {pair_tensor.shape[-1]}")

		label_data = label_cache.get(protein_id)
		if pair_tensor.shape[0] != label_data["length"]:
			raise ValueError(
				f"{protein_id}: representation length {pair_tensor.shape[0]} "
				f"!= coords length {label_data['length']}"
			)

		pairs = label_data["pairs"]
		y = label_data["labels"]
		x = pair_tensor[pairs[:, 0], pairs[:, 1], :]
		features.append(x)
		labels.append(y)
		end = start + int(y.numel())
		protein_slices[protein_id] = slice(start, end)
		start = end

	if not features:
		raise ValueError(f"No proteins loaded for timestep={timestep} repr_type={repr_type}")

	return {
		"X": torch.cat(features, dim=0),
		"y": torch.cat(labels, dim=0).float(),
		"protein_slices": protein_slices,
		"n_proteins": len(protein_ids),
	}


def standardize(train_x, val_x, test_x):
	mean = train_x.mean(dim=0, keepdim=True)
	std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
	return (train_x - mean) / std, (val_x - mean) / std, (test_x - mean) / std, mean, std


def make_loader(x, y, batch_size, seed):
	generator = torch.Generator()
	generator.manual_seed(seed)
	dataset = TensorDataset(x.float(), y.float())
	return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)


def predict_logits(model, x, device, batch_size):
	model.eval()
	outputs = []
	loader = DataLoader(TensorDataset(x.float()), batch_size=batch_size)
	with torch.no_grad():
		for (xb,) in loader:
			outputs.append(model(xb.to(device)).squeeze(-1).detach().cpu())
	return torch.cat(outputs, dim=0).numpy()


def safe_auprc(y_true, scores):
	y_true = np.asarray(y_true)
	scores = np.asarray(scores)
	if y_true.size == 0 or y_true.sum() == 0:
		return float("nan")
	return float(average_precision_score(y_true, scores))


def train_once(train_x, train_y, val_x, val_y, d_pair, pos_weight, args, batch_size):
	device = torch.device(args.device)
	model = nn.Linear(d_pair, 1).to(device)
	loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
	train_loader = make_loader(train_x, train_y, batch_size, args.seed)

	best_state = None
	best_epoch = 0
	best_auprc = -np.inf
	patience_left = args.patience

	for epoch in range(1, args.epochs + 1):
		model.train()
		total_loss = 0.0
		total_seen = 0
		for xb, yb in train_loader:
			xb = xb.to(device)
			yb = yb.to(device)
			optimizer.zero_grad(set_to_none=True)
			logits = model(xb).squeeze(-1)
			loss = loss_fn(logits, yb)
			loss.backward()
			optimizer.step()
			total_loss += float(loss.detach().cpu()) * int(yb.numel())
			total_seen += int(yb.numel())

		val_scores = predict_logits(model, val_x, device, args.eval_batch_size)
		val_auprc = safe_auprc(val_y.numpy(), val_scores)
		train_loss = total_loss / max(total_seen, 1)
		print(f"epoch={epoch} train_loss={train_loss:.6f} val_auprc={val_auprc:.6f}", flush=True)

		if val_auprc > best_auprc:
			best_auprc = val_auprc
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


def train_with_oom_fallback(train_x, train_y, val_x, val_y, d_pair, pos_weight, args):
	try:
		return train_once(train_x, train_y, val_x, val_y, d_pair, pos_weight, args, args.batch_size)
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
		return train_once(train_x, train_y, val_x, val_y, d_pair, pos_weight, args, args.oom_batch_size)


def split_metrics(split_name, y, scores, n_proteins, best_epoch, ci_low=np.nan, ci_high=np.nan):
	y_np = y.numpy()
	return {
		"split": split_name,
		"auprc": safe_auprc(y_np, scores),
		"auprc_ci_low": ci_low,
		"auprc_ci_high": ci_high,
		"prevalence": float(y_np.mean()) if y_np.size else float("nan"),
		"n_pairs": int(y_np.size),
		"n_proteins": int(n_proteins),
		"best_epoch": int(best_epoch),
	}


def bootstrap_test_auprc(test_y, test_scores, protein_slices, n_bootstrap, seed):
	rng = np.random.default_rng(seed)
	protein_ids = np.array(list(protein_slices.keys()))
	values = []
	y_np = test_y.numpy()

	for _ in range(n_bootstrap):
		sampled = rng.choice(protein_ids, size=len(protein_ids), replace=True)
		labels = []
		scores = []
		for protein_id in sampled:
			sl = protein_slices[str(protein_id)]
			labels.append(y_np[sl])
			scores.append(test_scores[sl])
		values.append(safe_auprc(np.concatenate(labels), np.concatenate(scores)))
	return np.array(values, dtype=np.float64)


def save_probe(path, model, repr_type, timestep, d_pair, mean, std, pos_weight, best_epoch, args):
	torch.save(
		{
			"state_dict": model.state_dict(),
			"repr_type": repr_type,
			"timestep": timestep,
			"seed": args.seed,
			"noise_seed": args.noise_seed,
			"d_pair": d_pair,
			"mean": mean.squeeze(0),
			"std": std.squeeze(0),
			"pos_weight": float(pos_weight),
			"best_epoch": int(best_epoch),
			"seq_sep": int(args.seq_sep),
			"contact_threshold_angstrom": CONTACT_THRESHOLD_A,
		},
		path,
	)


def run_probe_for_timestep(args, split_proteins, label_cache, repr_type, timestep, d_pair, pos_weight):
	print(f"Loading {repr_type} timestep={timestep}", flush=True)
	train = load_split_dataset(args.repr_dir, split_proteins["train"], timestep, repr_type, args.noise_seed, label_cache)
	val = load_split_dataset(args.repr_dir, split_proteins["val"], timestep, repr_type, args.noise_seed, label_cache)
	test = load_split_dataset(args.repr_dir, split_proteins["test"], timestep, repr_type, args.noise_seed, label_cache)

	train["X"], val["X"], test["X"], mean, std = standardize(train["X"], val["X"], test["X"])
	print(
		f"Training {repr_type} timestep={timestep} "
		f"train_pairs={train['y'].numel()} val_pairs={val['y'].numel()} test_pairs={test['y'].numel()}",
		flush=True,
	)

	model, best_epoch = train_with_oom_fallback(
		train["X"],
		train["y"],
		val["X"],
		val["y"],
		d_pair,
		pos_weight,
		args,
	)

	device = torch.device(args.device)
	train_scores = predict_logits(model, train["X"], device, args.eval_batch_size)
	val_scores = predict_logits(model, val["X"], device, args.eval_batch_size)
	test_scores = predict_logits(model, test["X"], device, args.eval_batch_size)

	bootstrap_values = bootstrap_test_auprc(
		test["y"],
		test_scores,
		test["protein_slices"],
		args.bootstrap_samples,
		args.seed + timestep,
	)
	ci_low, ci_high = np.nanpercentile(bootstrap_values, [2.5, 97.5])

	rows = []
	for split_name, data, scores, low, high in (
		("train", train, train_scores, np.nan, np.nan),
		("val", val, val_scores, np.nan, np.nan),
		("test", test, test_scores, ci_low, ci_high),
	):
		row = split_metrics(split_name, data["y"], scores, data["n_proteins"], best_epoch, low, high)
		row.update({"repr_type": repr_type, "timestep": timestep})
		rows.append(row)

	bootstrap_path = args.outdir / f"bootstrap_{repr_type}_t{timestep}.csv"
	pd.DataFrame(
		{
			"repr_type": repr_type,
			"timestep": timestep,
			"bootstrap_idx": np.arange(args.bootstrap_samples),
			"auprc": bootstrap_values,
		}
	).to_csv(bootstrap_path, index=False)

	probe_path = args.outdir / f"probe_{repr_type}_t{timestep}.pt"
	save_probe(probe_path, model.cpu(), repr_type, timestep, d_pair, mean, std, pos_weight, best_epoch, args)
	print(f"Wrote {probe_path}", flush=True)
	print(f"Wrote {bootstrap_path}", flush=True)
	return rows


def run(args):
	args.outdir.mkdir(parents=True, exist_ok=True)
	if args.device == "cuda" and not torch.cuda.is_available():
		args.device = "cpu"
		print("CUDA unavailable; using CPU.", flush=True)

	split_proteins = load_splits(args.split_file)
	all_proteins = sorted(set().union(*split_proteins.values()))
	label_cache = ContactLabelCache(args.label_dir, args.seq_sep)
	pos_weight, n_pos, n_neg = compute_train_pos_weight(split_proteins["train"], label_cache)
	print(
		f"Fixed train pos_weight={pos_weight:.6f} from ground-truth labels "
		f"(train positives={n_pos}, train negatives={n_neg})",
		flush=True,
	)

	all_rows = []
	for repr_type in parse_csv_strings(args.repr_type):
		timesteps = parse_csv_ints(args.timesteps) if args.timesteps else infer_timesteps(
			args.repr_dir,
			all_proteins,
			repr_type,
			args.noise_seed,
		)
		d_pair = verify_repr_files(args.repr_dir, split_proteins, timesteps, repr_type, args.noise_seed)
		print(f"Verified D_pair={d_pair} for repr_type={repr_type}", flush=True)

		for timestep in timesteps:
			rows = run_probe_for_timestep(args, split_proteins, label_cache, repr_type, timestep, d_pair, pos_weight)
			all_rows.extend(rows)
			metrics = pd.DataFrame(all_rows)
			cols = [
				"repr_type",
				"timestep",
				"split",
				"auprc",
				"auprc_ci_low",
				"auprc_ci_high",
				"prevalence",
				"n_pairs",
				"n_proteins",
				"best_epoch",
			]
			metrics[cols].to_csv(args.outdir / "metrics.csv", index=False)
			print(f"Updated {args.outdir / 'metrics.csv'}", flush=True)


def main():
	parser = argparse.ArgumentParser(description="Train full-negative contact probes on Genie 2 pair representations.")
	parser.add_argument("--repr-dir", type=Path, required=True)
	parser.add_argument("--split-file", type=Path, required=True)
	parser.add_argument("--label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument("--outdir", type=Path, required=True)
	parser.add_argument("--repr-type", default="pair_post_transform")
	parser.add_argument("--timesteps", default="")
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--epochs", type=int, default=50)
	parser.add_argument("--patience", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--batch-size", type=int, default=16384)
	parser.add_argument("--oom-batch-size", type=int, default=4096)
	parser.add_argument("--eval-batch-size", type=int, default=65536)
	parser.add_argument("--bootstrap-samples", type=int, default=1000)
	parser.add_argument("--seq-sep", type=int, default=6)
	args = parser.parse_args()

	set_seeds(args.seed)
	run(args)


if __name__ == "__main__":
	main()
