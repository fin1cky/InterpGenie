#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
import subprocess
import time
import warnings
from pathlib import Path

import matplotlib

default_mpl_config = Path("handoff_outputs/probes_ss8/cache/matplotlib")
default_mpl_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(default_mpl_config))
default_xdg_cache = Path("handoff_outputs/probes_ss8/cache/xdg")
default_xdg_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(default_xdg_cache))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from Bio.PDB import DSSP, PDBParser
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SS8_ORDER = ["H", "G", "I", "E", "B", "T", "S", "C"]
SS8_TO_INT = {name: idx for idx, name in enumerate(SS8_ORDER)}
SPIKE_TIMEOUT_SECONDS = 30 * 60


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

	metadata = df.copy()
	metadata["protein_id"] = metadata["protein_id"].astype(str)
	for col in ("length", "ss_class"):
		if col not in metadata.columns:
			metadata[col] = np.nan
	metadata = metadata.set_index("protein_id")

	split_sets = {
		name: set(df.loc[df["split"] == name, "protein_id"].astype(str))
		for name in ("train", "val", "test")
	}
	for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
		if split_sets[left] & split_sets[right]:
			raise ValueError(f"{left} and {right} protein IDs overlap")

	return {
		name: sorted(split_sets[name])
		for name in ("train", "val", "test")
	}, metadata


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


def load_ss8_labels(label_dir, protein_id):
	path = label_dir / protein_id / "ss8_labels.pt"
	y = load_tensor(path).long()
	if y.ndim != 1:
		raise ValueError(f"{protein_id}: expected ss8_labels.pt shape [N], got {tuple(y.shape)}")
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
	protein_slices = {}
	start = 0
	for protein_id in protein_ids:
		x = load_tensor(repr_path(repr_dir, protein_id, timestep, repr_type, seed)).float()
		y = load_ss8_labels(label_dir, protein_id)
		if x.ndim != 2:
			raise ValueError(f"{protein_id}: expected single tensor [N, D], got {tuple(x.shape)}")
		if x.shape[0] != y.shape[0]:
			raise ValueError(
				f"{protein_id}: representation length {x.shape[0]} != ss8 label length {y.shape[0]}"
			)
		features.append(x)
		labels.append(y)
		end = start + int(y.numel())
		protein_slices[protein_id] = slice(start, end)
		start = end
		n_residues += int(y.numel())
	if not features:
		raise ValueError(f"No proteins loaded for timestep={timestep} repr_type={repr_type}")
	return {
		"X": torch.cat(features, dim=0),
		"y": torch.cat(labels, dim=0),
		"n_proteins": len(protein_ids),
		"n_residues": n_residues,
		"protein_slices": protein_slices,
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


def resolve_device(requested):
	if requested != "auto":
		return requested
	if torch.backends.mps.is_available():
		return "mps"
	if torch.cuda.is_available():
		return "cuda"
	return "cpu"


def predict_logits(model, x, device, batch_size):
	model.eval()
	outputs = []
	loader = DataLoader(TensorDataset(x.float()), batch_size=batch_size)
	with torch.no_grad():
		for (xb,) in loader:
			outputs.append(model(xb.to(device)).detach().cpu())
	return torch.cat(outputs, dim=0).numpy()


def class_weights(train_y):
	counts = torch.bincount(train_y, minlength=len(SS8_ORDER)).float()
	weights = 1.0 / torch.sqrt(counts.clamp_min(1.0))
	weights = weights * (len(SS8_ORDER) / weights.sum())
	return weights


def train_once(train_x, train_y, val_x, val_y, d_single, weights, args, batch_size):
	device = torch.device(args.device)
	model = nn.Linear(d_single, len(SS8_ORDER)).to(device)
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
		oom_tokens = ("out of memory", "mps backend out of memory", "resource exhausted")
		if not any(token in message for token in oom_tokens) or args.batch_size <= args.oom_batch_size:
			raise
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		args.oom_events += 1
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
		"n_residues": int(n_residues),
		"n_proteins": int(n_proteins),
		"best_epoch": int(best_epoch),
	}
	return rows


def per_class_rows(timestep, split_name, y, pred):
	rows = []
	for class_idx, class_name in enumerate(SS8_ORDER):
		rows.append(
			{
				"timestep": int(timestep),
				"split": split_name,
				"class_idx": int(class_idx),
				"class_name": class_name,
				"f1": float(f1_score(y, pred, labels=[class_idx], average="macro", zero_division=0)),
				"support": int((np.asarray(y) == class_idx).sum()),
			}
		)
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


def load_ss3_drop_table(path):
	if not path.exists():
		raise FileNotFoundError(path)
	df = pd.read_csv(path)
	required = {"protein_id", "length", "ss_class", "single_final_macro_f1_t400", "single_final_macro_f1_t10", "ss_drop_t400_to_t10"}
	if not required.issubset(df.columns):
		raise ValueError(f"{path} missing columns: {sorted(required - set(df.columns))}")
	return df


def detect_dssp_command():
	for name in ("mkdssp", "dssp"):
		path = shutil.which(name)
		if path:
			return path
	return None


def try_install_dssp():
	commands = []
	conda = shutil.which("conda")
	brew = shutil.which("brew")
	if conda:
		commands.append([conda, "install", "-y", "-c", "salilab", "dssp"])
	if brew:
		commands.append([brew, "install", "dssp"])
	errors = []
	for cmd in commands:
		try:
			print(f"Attempting install: {' '.join(cmd)}", flush=True)
			subprocess.run(cmd, check=True)
			path = detect_dssp_command()
			if path:
				return path
		except Exception as exc:
			errors.append(f"{' '.join(cmd)} -> {exc}")
	return None, errors


def dssp_char_to_int(char):
	if char in SS8_TO_INT:
		return SS8_TO_INT[char]
	return SS8_TO_INT["C"]


def generate_ss8_labels_for_protein(protein_id, pdb_dir, label_dir_ss8, coords_label_dir, dssp_cmd):
	pdb_path = pdb_dir / f"{protein_id}.pdb"
	if not pdb_path.exists():
		raise FileNotFoundError(pdb_path)

	parser = PDBParser(QUIET=True)
	structure = parser.get_structure(protein_id, str(pdb_path))
	model = structure[0]
	with warnings.catch_warnings():
		warnings.filterwarnings("ignore", category=UserWarning, module="Bio.PDB.DSSP")
		dssp = DSSP(model, str(pdb_path), dssp=dssp_cmd)

	labels = []
	for key in dssp.keys():
		sec = dssp[key][2]
		labels.append(dssp_char_to_int(sec))
	labels = torch.tensor(labels, dtype=torch.long)

	coords = load_coords(coords_label_dir, protein_id)
	if labels.numel() != coords.shape[0]:
		raise ValueError(
			f"{protein_id}: DSSP label length {labels.numel()} != coords length {coords.shape[0]}"
		)

	out_dir = label_dir_ss8 / protein_id
	out_dir.mkdir(parents=True, exist_ok=True)
	out_path = out_dir / "ss8_labels.pt"
	torch.save(labels, out_path)

	counts = torch.bincount(labels, minlength=len(SS8_ORDER)).tolist()
	return {
		"protein_id": protein_id,
		"length": int(labels.numel()),
		"counts": counts,
		"labels": labels,
		"out_path": out_path,
	}


def maybe_load_existing_ss8_labels(protein_id, label_dir_ss8, coords_label_dir):
	path = label_dir_ss8 / protein_id / "ss8_labels.pt"
	if not path.exists():
		return None
	labels = load_tensor(path).long()
	coords = load_coords(coords_label_dir, protein_id)
	if labels.ndim != 1 or labels.numel() != coords.shape[0]:
		return None
	counts = torch.bincount(labels, minlength=len(SS8_ORDER)).tolist()
	return {
		"protein_id": protein_id,
		"length": int(labels.numel()),
		"counts": counts,
		"labels": labels,
		"out_path": path,
		"reused": True,
	}


def ensure_spike_timeout(start_time, failure_path, step_name):
	elapsed = time.monotonic() - start_time
	if elapsed > SPIKE_TIMEOUT_SECONDS:
		message = f"Spike timeout after {elapsed:.1f}s at step: {step_name}\n"
		failure_path.parent.mkdir(parents=True, exist_ok=True)
		failure_path.write_text(message)
		raise TimeoutError(message.strip())


def run_setup_spike(args, split_proteins, failure_path):
	start_time = time.monotonic()
	failure_path.parent.mkdir(parents=True, exist_ok=True)
	if failure_path.exists():
		failure_path.unlink()

	dssp_cmd = detect_dssp_command()
	if dssp_cmd is None:
		result = try_install_dssp()
		if isinstance(result, tuple):
			dssp_cmd, errors = result
		else:
			dssp_cmd = result
			errors = []
		if dssp_cmd is None:
			message = "DSSP not installed. Install attempts failed:\n" + "\n".join(errors) + "\n"
			failure_path.write_text(message)
			raise RuntimeError(message.strip())
	ensure_spike_timeout(start_time, failure_path, "dssp detection/install")

	test_protein = split_proteins["test"][0]
	ensure_spike_timeout(start_time, failure_path, "test protein selection")

	spike = generate_ss8_labels_for_protein(
		test_protein,
		args.pdb_dir,
		args.label_dir_ss8,
		args.coords_label_dir,
		dssp_cmd,
	)
	ensure_spike_timeout(start_time, failure_path, "DSSP generation")

	counts = {SS8_ORDER[idx]: int(count) for idx, count in enumerate(spike["counts"]) if count}
	first20 = spike["labels"][:20].tolist()
	print(f"SPIKE protein_id={spike['protein_id']}", flush=True)
	print(f"SPIKE length={spike['length']}", flush=True)
	print(f"SPIKE class_distribution={counts}", flush=True)
	print(f"SPIKE first20={first20}", flush=True)

	return dssp_cmd, spike


def generate_all_ss8_labels(args, protein_ids, dssp_cmd, skipped_path):
	skipped = []
	generated = []
	for idx, protein_id in enumerate(protein_ids, start=1):
		try:
			result = maybe_load_existing_ss8_labels(protein_id, args.label_dir_ss8, args.coords_label_dir)
			if result is None:
				result = generate_ss8_labels_for_protein(
					protein_id,
					args.pdb_dir,
					args.label_dir_ss8,
					args.coords_label_dir,
					dssp_cmd,
				)
			generated.append(result)
		except Exception as exc:
			skipped.append((protein_id, str(exc)))
			print(f"[skip] {protein_id}: {exc}", flush=True)
		if idx % 50 == 0 or idx == len(protein_ids):
			print(
				f"DSSP8 labels: processed {idx}/{len(protein_ids)} "
				f"(generated_or_reused={len(generated)} skipped={len(skipped)})",
				flush=True,
			)

	skipped_path.parent.mkdir(parents=True, exist_ok=True)
	if skipped:
		skipped_path.write_text(
			"\n".join(f"{protein_id}\t{reason}" for protein_id, reason in skipped) + "\n"
		)
	else:
		skipped_path.write_text("")
	return generated, skipped


def filter_splits_to_available(split_proteins, label_dir_ss8):
	filtered = {}
	for split_name, protein_ids in split_proteins.items():
		filtered[split_name] = [
			protein_id
			for protein_id in protein_ids
			if (label_dir_ss8 / protein_id / "ss8_labels.pt").exists()
		]
	return filtered


def run_probe_for_timestep(args, split_proteins, metadata, repr_type, timestep, d_single):
	print(f"Loading {repr_type} timestep={timestep}", flush=True)
	train = load_split_dataset(args.repr_dir, split_proteins["train"], timestep, repr_type, args.noise_seed, args.label_dir_ss8)
	val = load_split_dataset(args.repr_dir, split_proteins["val"], timestep, repr_type, args.noise_seed, args.label_dir_ss8)
	test = load_split_dataset(args.repr_dir, split_proteins["test"], timestep, repr_type, args.noise_seed, args.label_dir_ss8)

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
	metric_rows = []
	per_class = []
	per_protein = []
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
		metric_rows.append(row)
		per_class.extend(per_class_rows(timestep, split_name, data["y"].numpy(), pred))

		if split_name == "test":
			for protein_id, sl in data["protein_slices"].items():
				y_true = data["y"][sl].numpy()
				y_pred = pred[sl]
				meta = metadata.loc[protein_id]
				per_protein.append(
					{
						"protein_id": protein_id,
						"timestep": int(timestep),
						"macro_f1": float(f1_score(y_true, y_pred, average="macro")),
						"length": int(meta["length"]) if pd.notna(meta["length"]) else int(len(y_true)),
						"ss_class": meta["ss_class"] if pd.notna(meta["ss_class"]) else "unknown",
					}
				)

	probe_path = args.outdir / f"probe_{repr_type}_t{timestep}.pt"
	save_probe(probe_path, model.cpu(), repr_type, timestep, d_single, mean, std, weights, best_epoch, args)
	print(f"Wrote {probe_path}", flush=True)
	return metric_rows, per_class, per_protein


def write_curve_plot(metrics_df, outpath):
	test = metrics_df[(metrics_df["split"] == "test") & (metrics_df["repr_type"] == "single_final")].copy()
	test = test.sort_values("timestep", ascending=False)
	plt.figure(figsize=(7, 4.5))
	plt.plot(test["timestep"], test["macro_f1"], marker="o")
	plt.gca().invert_xaxis()
	plt.xlabel("Diffusion timestep")
	plt.ylabel("Macro-F1 (8-class DSSP)")
	plt.title("8-class DSSP decodability from single_final")
	plt.tight_layout()
	plt.savefig(outpath, dpi=200)
	plt.close()


def write_headline(args, metrics_df, per_protein_t400_t10):
	ss3_metrics = pd.read_csv(args.ss3_metrics)
	ss3_test = ss3_metrics[(ss3_metrics["repr_type"] == "single_final") & (ss3_metrics["split"] == "test")]
	ss3_400 = float(ss3_test.loc[ss3_test["timestep"] == 400, "macro_f1"].iloc[0])
	ss3_10 = float(ss3_test.loc[ss3_test["timestep"] == 10, "macro_f1"].iloc[0])
	ss3_drop = ss3_400 - ss3_10

	ss8_test = metrics_df[(metrics_df["repr_type"] == "single_final") & (metrics_df["split"] == "test")]
	ss8_400 = float(ss8_test.loc[ss8_test["timestep"] == 400, "macro_f1"].iloc[0])
	ss8_10 = float(ss8_test.loc[ss8_test["timestep"] == 10, "macro_f1"].iloc[0])
	ss8_drop = ss8_400 - ss8_10

	ratio = float(ss8_drop / ss3_drop) if abs(ss3_drop) > 1e-12 else float("nan")

	ss3_per = load_ss3_drop_table(args.ss3_per_protein)
	joined = ss3_per.merge(
		per_protein_t400_t10[["protein_id", "ss_drop_8class_t400_to_t10"]],
		on="protein_id",
		how="inner",
	)
	pearson = float(
		joined["ss_drop_t400_to_t10"].corr(joined["ss_drop_8class_t400_to_t10"], method="pearson")
	)

	text = (
		f"3-class pooled drop (t=400 -> t=10): {ss3_drop:.6f}\n"
		f"8-class pooled drop (t=400 -> t=10): {ss8_drop:.6f}\n"
		f"8-class / 3-class drop ratio: {ratio:.6f}\n"
		f"Pearson correlation of per-protein drops: {pearson:.6f}\n"
	)
	(args.outdir / "headline.txt").write_text(text)
	return {
		"ss3_drop": ss3_drop,
		"ss8_drop": ss8_drop,
		"ratio": ratio,
		"pearson": pearson,
		"joined_rows": int(len(joined)),
	}


def verdict_from_ratio(ratio):
	if np.isnan(ratio):
		return "undetermined"
	if ratio < 0.8:
		return "smaller"
	if ratio > 1.25:
		return "larger"
	return "comparable"


def write_summary(args, status, headline, skipped, metrics_df):
	lines = [
		"# DSSP8 Probe Summary",
		"",
		f"- Pipeline status: **{status}**",
		f"- 3-class pooled drop (t=400 -> t=10): `{headline['ss3_drop']:.6f}`",
		f"- 8-class pooled drop (t=400 -> t=10): `{headline['ss8_drop']:.6f}`",
		f"- Drop ratio (8-class / 3-class): `{headline['ratio']:.6f}`",
		f"- Pearson correlation of per-protein drops: `{headline['pearson']:.6f}`",
		f"- Verdict: the 8-class drop is **{verdict_from_ratio(headline['ratio'])}** relative to the 3-class drop.",
		"",
		"## Anomalies",
		"",
		f"- Skipped proteins during DSSP label generation: `{len(skipped)}`",
		f"- OOM fallback events: `{args.oom_events}`",
	]
	if len(skipped) > 0:
		lines.append(f"- Skipped IDs logged to `{args.outdir / 'skipped_proteins.txt'}`")

	test = metrics_df[(metrics_df["repr_type"] == "single_final") & (metrics_df["split"] == "test")]
	near_cap = test[test["best_epoch"] >= args.epochs - 1]
	lines.append(f"- Test timesteps with best_epoch at training cap: `{len(near_cap)}`")
	(args.outdir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def write_failure(path, message):
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(message.rstrip() + "\n")


def run_pipeline(args):
	split_proteins, metadata = load_splits(args.split_file)
	spike_failure_path = args.spike_failure

	dssp_cmd, _ = run_setup_spike(args, split_proteins, spike_failure_path)

	all_proteins = sorted(set().union(*split_proteins.values()))
	_, skipped = generate_all_ss8_labels(args, all_proteins, dssp_cmd, args.outdir / "skipped_proteins.txt")

	available_splits = filter_splits_to_available(split_proteins, args.label_dir_ss8)
	for split_name in ("train", "val", "test"):
		if not available_splits[split_name]:
			raise ValueError(f"No proteins available for split {split_name} after DSSP label generation")

	args.outdir.mkdir(parents=True, exist_ok=True)
	timesteps = parse_csv_ints(args.timesteps) if args.timesteps else infer_timesteps(
		args.repr_dir,
		sorted(set().union(*available_splits.values())),
		"single_final",
		args.noise_seed,
	)
	repr_types = parse_csv_strings(args.repr_type)

	metric_rows = []
	per_class_rows_all = []
	per_protein_rows = []
	for repr_type in repr_types:
		d_single = verify_repr_files(args.repr_dir, available_splits, timesteps, repr_type, args.noise_seed)
		print(f"Verified D_single={d_single} for repr_type={repr_type}", flush=True)
		for timestep in timesteps:
			rows, class_rows, protein_rows = run_probe_for_timestep(args, available_splits, metadata, repr_type, timestep, d_single)
			metric_rows.extend(rows)
			per_class_rows_all.extend(class_rows)
			per_protein_rows.extend(protein_rows)

	metrics_df = pd.DataFrame(metric_rows)
	metrics_df = metrics_df[
		["repr_type", "timestep", "split", "macro_f1", "accuracy", "n_residues", "n_proteins", "best_epoch"]
	].sort_values(["repr_type", "timestep", "split"])
	metrics_df.to_csv(args.outdir / "metrics.csv", index=False)

	per_class_df = pd.DataFrame(per_class_rows_all).sort_values(["timestep", "split", "class_idx"])
	per_class_df.to_csv(args.outdir / "per_class_f1.csv", index=False)

	per_protein_df = pd.DataFrame(per_protein_rows)
	t400 = per_protein_df[per_protein_df["timestep"] == 400][["protein_id", "length", "ss_class", "macro_f1"]].rename(
		columns={"macro_f1": "macro_f1_t400_8class"}
	)
	t10 = per_protein_df[per_protein_df["timestep"] == 10][["protein_id", "macro_f1"]].rename(
		columns={"macro_f1": "macro_f1_t10_8class"}
	)
	per_protein_t400_t10 = t400.merge(t10, on="protein_id", how="inner")
	per_protein_t400_t10["ss_drop_8class_t400_to_t10"] = (
		per_protein_t400_t10["macro_f1_t400_8class"] - per_protein_t400_t10["macro_f1_t10_8class"]
	)
	per_protein_t400_t10.to_csv(args.outdir / "per_protein_t400_t10.csv", index=False)

	write_curve_plot(metrics_df, args.outdir / "curve.png")
	headline = write_headline(args, metrics_df, per_protein_t400_t10)
	write_summary(args, "success" if not skipped else "partial", headline, skipped, metrics_df)

	(args.outdir / "run_metadata.json").write_text(
		json.dumps(
			{
				"dssp_cmd": dssp_cmd,
				"timesteps": timesteps,
				"repr_types": repr_types,
				"skipped_count": len(skipped),
				"oom_events": args.oom_events,
			},
			indent=2,
		)
	)


def main():
	parser = argparse.ArgumentParser(description="Train 8-class DSSP probes on Genie 2 single representations.")
	parser.add_argument("--repr-dir", type=Path, default=Path("genie2_interp_representations/outputs/interp/representations"))
	parser.add_argument("--split-file", type=Path, default=Path("genie2_interp_representations/outputs/interp/splits.csv"))
	parser.add_argument("--coords-label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument("--label-dir-ss8", type=Path, default=Path("data/labels_dssp8"))
	parser.add_argument("--pdb-dir", type=Path, default=Path("data/pdb"))
	parser.add_argument("--outdir", type=Path, default=Path("handoff_outputs/probes_ss8"))
	parser.add_argument("--repr-type", default="single_final")
	parser.add_argument("--timesteps", default="1000,800,600,400,200,100,50,25,10,1")
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--device", default="auto")
	parser.add_argument("--epochs", type=int, default=30)
	parser.add_argument("--patience", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--oom-batch-size", type=int, default=4096)
	parser.add_argument("--eval-batch-size", type=int, default=8192)
	parser.add_argument("--ss3-metrics", type=Path, default=Path("handoff_outputs/probes_ss/metrics.csv"))
	parser.add_argument("--ss3-per-protein", type=Path, default=Path("handoff_outputs/per_protein_contacts/per_protein_ss_drop.csv"))
	parser.add_argument("--spike-failure", type=Path, default=Path("handoff_outputs/dssp8_spike_failure.txt"))
	args = parser.parse_args()

	args.device = resolve_device(args.device)
	args.oom_events = 0
	set_seeds(args.seed)
	args.outdir.mkdir(parents=True, exist_ok=True)

	try:
		run_pipeline(args)
	except Exception as exc:
		if not args.outdir.exists():
			args.outdir.mkdir(parents=True, exist_ok=True)
		if not args.spike_failure.exists():
			write_failure(args.spike_failure, f"{type(exc).__name__}: {exc}")
		if not (args.outdir / "SUMMARY.md").exists():
			headline = {"ss3_drop": float("nan"), "ss8_drop": float("nan"), "ratio": float("nan"), "pearson": float("nan")}
			write_summary(args, "failed", headline, [], pd.DataFrame(columns=["repr_type", "timestep", "split", "macro_f1", "accuracy", "n_residues", "n_proteins", "best_epoch"]))
		raise


if __name__ == "__main__":
	main()
