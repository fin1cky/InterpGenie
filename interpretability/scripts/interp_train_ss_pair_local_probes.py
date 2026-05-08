#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_TIMESTEPS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 600, 400, 200, 100, 50, 25, 10, 1]
DEFAULT_SINGLE_METRICS = [
	 Path("handoff_outputs/probes_ss/metrics.csv"),
	 Path("colab_probe_outputs/probes_ss_dense/metrics.csv"),
]
DEFAULT_REPR_ROOTS = [
	Path("genie2_interp_representations/outputs/interp/representations"),
]
DEFAULT_DENSE_PARENT = Path.home() / "Downloads" / "dense_interp"
CLASS_NAMES = {
	0: "class_0",
	1: "class_1",
	2: "class_2",
}


def set_seeds(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def parse_csv_ints(value):
	return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_path_list(value):
	if not value:
		return []
	return [Path(part).expanduser() for part in value.split(",") if part.strip()]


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
	return {
		name: sorted(split_sets[name])
		for name in ("train", "val", "test")
	}


def load_tensor(path):
	if not path.exists():
		raise FileNotFoundError(path)
	return torch.load(path, map_location="cpu", weights_only=True)


def load_ss_labels(label_dir, protein_id):
	y = load_tensor(label_dir / protein_id / "ss_labels.pt").long()
	if y.ndim != 1:
		raise ValueError(f"{protein_id}: expected ss labels [N], got {tuple(y.shape)}")
	return y


def discover_dense_repr_roots(parent):
	parent = Path(parent).expanduser()
	if not parent.exists():
		return []
	roots = []
	for child in sorted(parent.iterdir()):
		repr_dir = child / "representations"
		if child.is_dir() and repr_dir.exists():
			roots.append(repr_dir)
	return roots


class RepresentationResolver:
	def __init__(self, roots):
		self.roots = [Path(root).expanduser() for root in roots if Path(root).expanduser().exists()]
		self.duplicates = {}

	def resolve(self, protein_id, timestep, repr_type, noise_seed=0):
		name = f"t{timestep}_s{noise_seed}_{repr_type}.pt"
		matches = []
		for root in self.roots:
			path = root / protein_id / name
			if path.exists():
				matches.append(path)
		if not matches:
			raise FileNotFoundError(f"Missing representation for {protein_id} timestep={timestep} repr_type={repr_type}")
		if len(matches) > 1:
			self.duplicates[(protein_id, timestep, repr_type, noise_seed)] = matches
		return matches[0]


def resolve_device(name):
	name = name.lower()
	if name == "auto":
		if torch.backends.mps.is_available():
			return torch.device("mps"), "mps"
		if torch.cuda.is_available():
			return torch.device("cuda"), "cuda"
		return torch.device("cpu"), "cpu"
	if name == "mps":
		if torch.backends.mps.is_available():
			return torch.device("mps"), "mps"
		return torch.device("cpu"), "cpu"
	if name == "cuda":
		if torch.cuda.is_available():
			return torch.device("cuda"), "cuda"
		return torch.device("cpu"), "cpu"
	return torch.device(name), name


def clear_device_cache(device_name):
	if device_name == "cuda" and torch.cuda.is_available():
		torch.cuda.empty_cache()
	elif device_name == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
		torch.mps.empty_cache()


def local_pair_features(pair_tensor, labels, window_k, min_neighbors):
	if pair_tensor.ndim != 3 or pair_tensor.shape[0] != pair_tensor.shape[1]:
		raise ValueError(f"expected pair tensor [N, N, D], got {tuple(pair_tensor.shape)}")
	n = pair_tensor.shape[0]
	if labels.shape[0] != n:
		raise ValueError(f"pair tensor length {n} != label length {labels.shape[0]}")

	idx = torch.arange(n)
	offset = (idx[:, None] - idx[None, :]).abs()
	neighbor_mask = (offset >= 1) & (offset <= window_k)
	counts = neighbor_mask.sum(dim=1)
	keep = counts >= min_neighbors
	if not bool(keep.any()):
		return pair_tensor.new_zeros((0, pair_tensor.shape[-1])), labels.new_zeros((0,), dtype=torch.long), keep

	masked = pair_tensor * neighbor_mask.unsqueeze(-1)
	pooled = masked.sum(dim=1) / counts.clamp_min(1).unsqueeze(-1)
	return pooled[keep], labels[keep], keep


def verify_repr_files(resolver, split_proteins, timesteps, repr_type, seed):
	example = None
	for timestep in timesteps:
		for protein_ids in split_proteins.values():
			for protein_id in protein_ids:
				path = resolver.resolve(protein_id, timestep, repr_type, seed)
				if example is None:
					example = path
	if example is None:
		raise ValueError("No representation files to verify")
	tensor = load_tensor(example)
	if tensor.ndim != 3 or tensor.shape[0] != tensor.shape[1]:
		raise ValueError(f"{example}: expected pair tensor [N, N, D], got {tuple(tensor.shape)}")
	return int(tensor.shape[-1])


def load_split_dataset(resolver, protein_ids, timestep, repr_type, seed, label_dir, window_k, min_neighbors):
	features = []
	labels = []
	n_total_residues = 0
	n_kept_residues = 0
	proteins_used = 0
	skipped_proteins = []

	for protein_id in protein_ids:
		pair_tensor = load_tensor(resolver.resolve(protein_id, timestep, repr_type, seed)).float()
		y = load_ss_labels(label_dir, protein_id)
		x, y_kept, keep = local_pair_features(pair_tensor, y, window_k, min_neighbors)
		n_total_residues += int(y.numel())
		n_kept_residues += int(y_kept.numel())
		if y_kept.numel() == 0:
			skipped_proteins.append(protein_id)
			continue
		features.append(x)
		labels.append(y_kept)
		proteins_used += 1

	if not features:
		raise ValueError(
			f"No residues loaded for timestep={timestep} repr_type={repr_type} window_k={window_k} "
			f"(all proteins skipped)"
		)
	return {
		"X": torch.cat(features, dim=0),
		"y": torch.cat(labels, dim=0),
		"n_residues": n_kept_residues,
		"n_total_residues": n_total_residues,
		"n_proteins": proteins_used,
		"skipped_proteins": skipped_proteins,
	}


def standardize(train_x, val_x, test_x):
	mean = train_x.mean(dim=0, keepdim=True)
	std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
	return (train_x - mean) / std, (val_x - mean) / std, (test_x - mean) / std, mean, std


def class_weights(train_y):
	counts = torch.bincount(train_y, minlength=3).float()
	weights = 1.0 / torch.sqrt(counts.clamp_min(1.0))
	weights = weights * (3.0 / weights.sum().clamp_min(1e-6))
	return weights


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


def train_once(train_x, train_y, val_x, val_y, d_input, weights, args, batch_size, device):
	model = nn.Linear(d_input, 3).to(device)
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


def train_with_oom_fallback(train_x, train_y, val_x, val_y, d_input, weights, args, device, device_name):
	try:
		return train_once(train_x, train_y, val_x, val_y, d_input, weights, args, args.batch_size, device)
	except RuntimeError as exc:
		message = str(exc).lower()
		if "out of memory" not in message or args.batch_size <= args.oom_batch_size:
			raise
		clear_device_cache(device_name)
		print(
			f"OOM with batch_size={args.batch_size}; retrying from scratch with batch_size={args.oom_batch_size}",
			flush=True,
		)
		return train_once(train_x, train_y, val_x, val_y, d_input, weights, args, args.oom_batch_size, device)


def metric_rows(split_name, y_true, pred, n_residues, n_proteins, best_epoch, repr_type, timestep):
	row = {
		"repr_type": repr_type,
		"timestep": int(timestep),
		"split": split_name,
		"macro_f1": float(f1_score(y_true, pred, average="macro")),
		"accuracy": float(accuracy_score(y_true, pred)),
		"n_residues": int(n_residues),
		"n_proteins": int(n_proteins),
		"best_epoch": int(best_epoch),
	}
	per_class_rows = []
	for class_idx in range(3):
		mask = np.asarray(y_true) == class_idx
		per_class_rows.append(
			{
				"timestep": int(timestep),
				"split": split_name,
				"class_idx": int(class_idx),
				"class_name": CLASS_NAMES[class_idx],
				"f1": float(f1_score(y_true, pred, labels=[class_idx], average="macro", zero_division=0)),
				"support": int(mask.sum()),
			}
		)
	return row, per_class_rows


def save_probe(path, model, timestep, mean, std, weights, best_epoch, args, selected_k):
	torch.save(
		{
			"state_dict": model.state_dict(),
			"repr_type": "pair_local",
			"timestep": int(timestep),
			"seed": args.seed,
			"noise_seed": args.noise_seed,
			"d_input": int(mean.shape[-1]),
			"mean": mean.squeeze(0),
			"std": std.squeeze(0),
			"class_weights": weights.cpu(),
			"best_epoch": int(best_epoch),
			"window_k": int(selected_k),
			"min_neighbors": int(args.min_neighbors),
		},
		path,
	)


def run_probe_for_timestep(args, split_proteins, resolver, timestep, window_k, device, device_name):
	print(f"Loading pair_local timestep={timestep} window_k={window_k}", flush=True)
	train = load_split_dataset(
		resolver,
		split_proteins["train"],
		timestep,
		"pair_post_transform",
		args.noise_seed,
		args.label_dir,
		window_k,
		args.min_neighbors,
	)
	val = load_split_dataset(
		resolver,
		split_proteins["val"],
		timestep,
		"pair_post_transform",
		args.noise_seed,
		args.label_dir,
		window_k,
		args.min_neighbors,
	)
	test = load_split_dataset(
		resolver,
		split_proteins["test"],
		timestep,
		"pair_post_transform",
		args.noise_seed,
		args.label_dir,
		window_k,
		args.min_neighbors,
	)

	d_input = int(train["X"].shape[-1])
	weights = class_weights(train["y"])
	train["X"], val["X"], test["X"], mean, std = standardize(train["X"], val["X"], test["X"])
	print(
		f"Training pair_local timestep={timestep} "
		f"train_residues={train['n_residues']} val_residues={val['n_residues']} test_residues={test['n_residues']}",
		flush=True,
	)

	model, best_epoch = train_with_oom_fallback(
		train["X"],
		train["y"],
		val["X"],
		val["y"],
		d_input,
		weights,
		args,
		device,
		device_name,
	)

	rows = []
	per_class_rows = []
	for split_name, data in (("train", train), ("val", val), ("test", test)):
		logits = predict_logits(model, data["X"], device, args.eval_batch_size)
		pred = logits.argmax(axis=1)
		row, class_rows = metric_rows(
			split_name,
			data["y"].numpy(),
			pred,
			data["n_residues"],
			data["n_proteins"],
			best_epoch,
			"pair_local",
			timestep,
		)
		rows.append(row)
		per_class_rows.extend(class_rows)

	return {
		"rows": rows,
		"per_class_rows": per_class_rows,
		"model": model.cpu(),
		"best_epoch": best_epoch,
		"mean": mean,
		"std": std,
		"weights": weights,
		"d_input": d_input,
		"stats": {
			"train_residues": train["n_residues"],
			"val_residues": val["n_residues"],
			"test_residues": test["n_residues"],
			"train_total_residues": train["n_total_residues"],
			"val_total_residues": val["n_total_residues"],
			"test_total_residues": test["n_total_residues"],
			"train_proteins": train["n_proteins"],
			"val_proteins": val["n_proteins"],
			"test_proteins": test["n_proteins"],
		},
	}


def load_single_curve(single_metric_paths):
	frames = []
	for path in single_metric_paths:
		if path.exists():
			frames.append(pd.read_csv(path))
	if not frames:
		raise FileNotFoundError("No single-track metrics files found for comparison")
	df = pd.concat(frames, ignore_index=True)
	df = df[(df["repr_type"] == "single_final") & (df["split"] == "test")].copy()
	df = df.sort_values("timestep", ascending=False).drop_duplicates(subset=["timestep"], keep="first")
	return df[["timestep", "macro_f1"]].rename(columns={"macro_f1": "single_final_macro_f1"})


def build_comparison(pair_metrics, single_curve):
	pair_test = pair_metrics[(pair_metrics["repr_type"] == "pair_local") & (pair_metrics["split"] == "test")].copy()
	pair_test = pair_test[["timestep", "macro_f1"]].rename(columns={"macro_f1": "pair_local_macro_f1"})
	comparison = single_curve.merge(pair_test, on="timestep", how="inner").sort_values("timestep", ascending=False)
	comparison["gap_pair_minus_single"] = comparison["pair_local_macro_f1"] - comparison["single_final_macro_f1"]
	return comparison


def describe_late_window_trend(comparison):
	sub = comparison[comparison["timestep"].between(10, 400)].copy()
	sub = sub[sub["timestep"] != 1]
	row400 = sub.loc[sub["timestep"] == 400]
	row10 = sub.loc[sub["timestep"] == 10]
	if row400.empty or row10.empty:
		return "unknown", float("nan"), float("nan")
	pair_delta = float(row10["pair_local_macro_f1"].iloc[0] - row400["pair_local_macro_f1"].iloc[0])
	single_delta = float(row10["single_final_macro_f1"].iloc[0] - row400["single_final_macro_f1"].iloc[0])
	if pair_delta >= 0.03:
		trend = "rising"
	elif pair_delta <= -0.03:
		trend = "falling"
	else:
		trend = "flat"
	return trend, pair_delta, single_delta


def classify_outcome(comparison):
	sub = comparison[comparison["timestep"].between(10, 400)].copy()
	sub = sub[sub["timestep"] != 1].sort_values("timestep", ascending=False)
	trend, pair_delta, single_delta = describe_late_window_trend(comparison)
	corr = float("nan")
	if len(sub) >= 3:
		corr = float(np.corrcoef(sub["single_final_macro_f1"], sub["pair_local_macro_f1"])[0, 1])
	row400 = sub.loc[sub["timestep"] == 400]
	pair_t400 = float(row400["pair_local_macro_f1"].iloc[0]) if not row400.empty else float("nan")
	pair_range = float(sub["pair_local_macro_f1"].max() - sub["pair_local_macro_f1"].min()) if not sub.empty else float("nan")

	if pair_delta >= 0.03 and single_delta <= -0.03:
		return "Information transfer", trend, pair_delta, single_delta, corr
	if abs(pair_delta) <= 0.05 and np.isfinite(pair_range) and pair_range <= 0.05 and np.isfinite(pair_t400) and pair_t400 >= 0.70:
		return "Always redundant", trend, pair_delta, single_delta, corr
	if pair_delta <= -0.05 and single_delta <= -0.05:
		if np.isfinite(corr) and corr >= 0.80:
			return "Track-agnostic decline", trend, pair_delta, single_delta, corr
		return "Information loss", trend, pair_delta, single_delta, corr
	if np.isfinite(corr) and corr >= 0.85:
		return "Track-agnostic decline", trend, pair_delta, single_delta, corr
	if pair_delta <= -0.05:
		return "Information loss", trend, pair_delta, single_delta, corr
	if pair_delta >= 0.03:
		return "Information transfer", trend, pair_delta, single_delta, corr
	return "Always redundant", trend, pair_delta, single_delta, corr


def plot_pair_vs_single(comparison, outpath):
	fig, axes = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, height_ratios=[3, 1.5])
	x = comparison["timestep"].to_numpy()
	axes[0].plot(x, comparison["single_final_macro_f1"], marker="o", linewidth=2, label="single_final")
	axes[0].plot(x, comparison["pair_local_macro_f1"], marker="o", linewidth=2, label="pair_local")
	axes[0].set_ylabel("Test macro-F1")
	axes[0].set_title("Secondary-structure decodability: single track vs local pair track")
	axes[0].legend()
	axes[0].grid(alpha=0.25)

	axes[1].plot(x, comparison["gap_pair_minus_single"], marker="o", color="#dd8452", linewidth=2)
	axes[1].axhline(0.0, color="black", linewidth=1, alpha=0.6)
	axes[1].set_ylabel("Gap")
	axes[1].set_xlabel("Timestep")
	axes[1].set_title("pair_local - single_final")
	axes[1].grid(alpha=0.25)

	for ax in axes:
		ax.invert_xaxis()

	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close()


def write_headline(outpath, comparison, selected_k, verdict, trend, pair_delta, single_delta, corr):
	def value_at(timestep, col):
		row = comparison.loc[comparison["timestep"] == timestep, col]
		return float(row.iloc[0]) if not row.empty else float("nan")

	single_400 = value_at(400, "single_final_macro_f1")
	pair_400 = value_at(400, "pair_local_macro_f1")
	single_10 = value_at(10, "single_final_macro_f1")
	pair_10 = value_at(10, "pair_local_macro_f1")

	lines = [
		f"Selected window K: {selected_k}",
		f"t=400 test macro-F1: single_final={single_400:.6f} pair_local={pair_400:.6f} gap_pair_minus_single={pair_400 - single_400:.6f}",
		f"t=10 test macro-F1: single_final={single_10:.6f} pair_local={pair_10:.6f} gap_pair_minus_single={pair_10 - single_10:.6f}",
		f"Late-window pair-local trend (400 -> 10): {trend} (delta={pair_delta:.6f})",
		f"Late-window single-final trend (400 -> 10): delta={single_delta:.6f}",
		f"Late-window curve correlation: {corr:.6f}" if np.isfinite(corr) else "Late-window curve correlation: nan",
		f"Verdict: {verdict}",
	]
	outpath.write_text("\n".join(lines) + "\n")


def write_summary(outpath, status, selected_k, attempts, comparison, verdict, trend, pair_delta, single_delta, corr, anomalies):
	lines = [
		"# Pair-track SS probe summary",
		"",
		f"- Pipeline status: {status}",
		f"- Selected window K: {selected_k if selected_k is not None else 'none'}",
		"- Validation attempts:",
	]
	for attempt in attempts:
		lines.append(
			f"  - K={attempt['k']}: val_macro_f1_t400={attempt['val_macro_f1_t400']:.6f} "
			f"test_macro_f1_t400={attempt['test_macro_f1_t400']:.6f} passed={attempt['passed']}"
		)

	if status == "success":
		def fmt_value(timestep, col):
			row = comparison.loc[comparison["timestep"] == timestep, col]
			return float(row.iloc[0]) if not row.empty else float("nan")

		single_400 = fmt_value(400, "single_final_macro_f1")
		pair_400 = fmt_value(400, "pair_local_macro_f1")
		single_10 = fmt_value(10, "single_final_macro_f1")
		pair_10 = fmt_value(10, "pair_local_macro_f1")

		lines.extend(
			[
				"",
				"## Headline numbers",
				f"- t=400: single_final={single_400:.6f}, pair_local={pair_400:.6f}, gap={pair_400 - single_400:.6f}",
				f"- t=10: single_final={single_10:.6f}, pair_local={pair_10:.6f}, gap={pair_10 - single_10:.6f}",
				f"- Pair-local late-window trend (400 -> 10): {trend} (delta={pair_delta:.6f})",
				f"- Single-final late-window delta (400 -> 10): {single_delta:.6f}",
				f"- Late-window curve correlation: {corr:.6f}" if np.isfinite(corr) else "- Late-window curve correlation: nan",
				"",
				"## Verdict",
				f"- Closest outcome: **{verdict}**",
			]
		)

	if anomalies:
		lines.extend(["", "## Anomalies"])
		for item in anomalies:
			lines.append(f"- {item}")

	outpath.write_text("\n".join(lines) + "\n")


def choose_window_k(args, split_proteins, resolver, device, device_name):
	candidates = []
	for value in [args.window_k, 2, 4]:
		if value not in candidates:
			candidates.append(value)

	attempts = []
	accepted_result = None
	accepted_k = None
	for window_k in candidates:
		print(f"Validation gate attempt with K={window_k}", flush=True)
		result = run_probe_for_timestep(args, split_proteins, resolver, 400, window_k, device, device_name)
		val_row = next(row for row in result["rows"] if row["split"] == "val")
		test_row = next(row for row in result["rows"] if row["split"] == "test")
		passed = float(val_row["macro_f1"]) >= args.validation_gate
		attempts.append(
			{
				"k": int(window_k),
				"val_macro_f1_t400": float(val_row["macro_f1"]),
				"test_macro_f1_t400": float(test_row["macro_f1"]),
				"passed": bool(passed),
			}
		)
		if passed:
			accepted_result = result
			accepted_k = window_k
			break

	return accepted_k, accepted_result, attempts


def run(args):
	args.outdir.mkdir(parents=True, exist_ok=True)
	device, device_name = resolve_device(args.device)
	print(f"Using device={device_name}", flush=True)

	split_proteins = load_splits(args.split_file)
	repr_roots = parse_path_list(args.repr_roots) if args.repr_roots else list(DEFAULT_REPR_ROOTS)
	repr_roots.extend(discover_dense_repr_roots(args.dense_parent))
	resolver = RepresentationResolver(repr_roots)
	single_metric_paths = parse_path_list(args.single_metrics) if args.single_metrics else list(DEFAULT_SINGLE_METRICS)
	timesteps = parse_csv_ints(args.timesteps) if args.timesteps else list(DEFAULT_TIMESTEPS)

	verify_repr_files(resolver, split_proteins, timesteps, "pair_post_transform", args.noise_seed)
	selected_k, t400_result, attempts = choose_window_k(args, split_proteins, resolver, device, device_name)

	if selected_k is None:
		write_summary(
			args.outdir / "SUMMARY.md",
			"failed_validation_gate",
			None,
			attempts,
			pd.DataFrame(),
			"none",
			"unknown",
			float("nan"),
			float("nan"),
			float("nan"),
			["Validation gate failed for K candidates: " + ", ".join(str(a["k"]) for a in attempts)],
		)
		(args.outdir / "headline.txt").write_text("Validation gate failed; no headline numbers produced.\n")
		(args.outdir / "metadata.json").write_text(
			json.dumps(
				{
					"status": "failed_validation_gate",
					"repr_roots": [str(p) for p in resolver.roots],
					"single_metric_paths": [str(p) for p in single_metric_paths if p.exists()],
					"attempts": attempts,
				},
				indent=2,
			)
			+ "\n"
		)
		raise SystemExit("Validation gate failed for all K candidates.")

	all_rows = []
	all_class_rows = []
	anomalies = []
	cached_results = {400: t400_result}

	for timestep in timesteps:
		result = cached_results.get(timestep)
		if result is None:
			result = run_probe_for_timestep(args, split_proteins, resolver, timestep, selected_k, device, device_name)
		all_rows.extend(result["rows"])
		all_class_rows.extend(result["per_class_rows"])
		save_probe(
			args.outdir / f"probe_pair_local_t{timestep}.pt",
			result["model"],
			timestep,
			result["mean"],
			result["std"],
			result["weights"],
			result["best_epoch"],
			args,
			selected_k,
		)
		stats = result["stats"]
		for split_name in ("train", "val", "test"):
			total = stats[f"{split_name}_total_residues"]
			kept = stats[f"{split_name}_residues"]
			if total and kept < total:
				retained = kept / total
				if retained < 0.95:
					anomalies.append(
						f"t={timestep} {split_name} retained only {retained:.3%} of residues after pair-local masking"
					)

		metrics = pd.DataFrame(all_rows).sort_values(["timestep", "split"], ascending=[False, True])
		metrics.to_csv(args.outdir / "metrics.csv", index=False)
		per_class = pd.DataFrame(all_class_rows).sort_values(["timestep", "split", "class_idx"], ascending=[False, True, True])
		per_class.to_csv(args.outdir / "per_class_f1.csv", index=False)
		print(f"Updated {args.outdir / 'metrics.csv'}", flush=True)

	single_curve = load_single_curve(single_metric_paths)
	comparison = build_comparison(metrics, single_curve)
	comparison.to_csv(args.outdir / "comparison.csv", index=False)
	plot_pair_vs_single(comparison, args.outdir / "pair_vs_single_ss.png")

	verdict, trend, pair_delta, single_delta, corr = classify_outcome(comparison)
	write_headline(args.outdir / "headline.txt", comparison, selected_k, verdict, trend, pair_delta, single_delta, corr)
	write_summary(
		args.outdir / "SUMMARY.md",
		"success",
		selected_k,
		attempts,
		comparison,
		verdict,
		trend,
		pair_delta,
		single_delta,
		corr,
		sorted(set(anomalies)),
	)
	(args.outdir / "metadata.json").write_text(
		json.dumps(
			{
				"status": "success",
				"selected_window_k": int(selected_k),
				"repr_roots": [str(p) for p in resolver.roots],
				"single_metric_paths": [str(p) for p in single_metric_paths if p.exists()],
				"timesteps": timesteps,
				"validation_attempts": attempts,
				"duplicate_repr_keys": {
					f"{protein_id}|{timestep}|{repr_type}|{noise_seed}": [str(p) for p in paths]
					for (protein_id, timestep, repr_type, noise_seed), paths in resolver.duplicates.items()
				},
			},
			indent=2,
		)
		+ "\n"
	)
	print(f"Wrote outputs to {args.outdir}", flush=True)


def main():
	parser = argparse.ArgumentParser(description="Train local pair-track secondary-structure probes on Genie 2 pair_post_transform representations.")
	parser.add_argument("--split-file", type=Path, default=Path("genie2_interp_representations/outputs/interp/splits.csv"))
	parser.add_argument("--label-dir", type=Path, default=Path("genie2_interp_representations/data/labels"))
	parser.add_argument("--repr-roots", default="")
	parser.add_argument("--dense-parent", type=Path, default=DEFAULT_DENSE_PARENT)
	parser.add_argument(
		"--single-metrics",
		default=",".join(str(p) for p in DEFAULT_SINGLE_METRICS),
		help="Comma-separated list of existing single-track SS metrics CSVs to merge for comparison.",
	)
	parser.add_argument("--outdir", type=Path, default=Path("handoff_outputs/probes_ss_pair"))
	parser.add_argument("--timesteps", default=",".join(str(t) for t in DEFAULT_TIMESTEPS))
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--device", default="auto")
	parser.add_argument("--epochs", type=int, default=30)
	parser.add_argument("--patience", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--oom-batch-size", type=int, default=4096)
	parser.add_argument("--eval-batch-size", type=int, default=65536)
	parser.add_argument("--window-k", type=int, default=3)
	parser.add_argument("--min-neighbors", type=int, default=2)
	parser.add_argument("--validation-gate", type=float, default=0.40)
	args = parser.parse_args()

	set_seeds(args.seed)
	run(args)


if __name__ == "__main__":
	main()
