#!/usr/bin/env python3
import argparse
import glob
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score


CONTACT_PATTERN = re.compile(r"probe_pair_post_transform_t(\d+)\.pt$")
SS_PATTERN = re.compile(r"probe_single_final_t(\d+)\.pt$")


def parse_csv_paths(value):
	return [Path(part.strip()).expanduser() for part in value.split(",") if part.strip()]


def parse_path_glob(value):
	return sorted(Path(p) for p in glob.glob(str(Path(value).expanduser())))


def load_tensor(path):
	if not path.exists():
		raise FileNotFoundError(path)
	return torch.load(path, map_location="cpu", weights_only=True)


def load_splits(path):
	df = pd.read_csv(path)
	required = {"protein_id", "split", "ss_class", "length"}
	missing = sorted(required - set(df.columns))
	if missing:
		raise ValueError(f"{path} missing split columns: {missing}")
	return df


def discover_probe_map(roots, pattern):
	found = {}
	for root in roots:
		if not root.exists():
			continue
		for path in sorted(root.glob("probe_*.pt")):
			match = pattern.match(path.name)
			if not match:
				continue
			timestep = int(match.group(1))
			found.setdefault(timestep, path)
	return dict(sorted(found.items(), reverse=True))


def discover_repr_roots(base_root, dense_glob):
	roots = []
	if base_root.exists():
		roots.append(base_root)
	for path in parse_path_glob(dense_glob):
		if path.exists():
			roots.append(path)
	if not roots:
		raise ValueError("No representation roots found")
	return roots


def repr_path(roots, protein_id, timestep, repr_type, noise_seed):
	name = f"t{timestep}_s{noise_seed}_{repr_type}.pt"
	for root in roots:
		path = root / protein_id / name
		if path.exists():
			return path
	raise FileNotFoundError(
		f"Missing representation for protein_id={protein_id} timestep={timestep} repr_type={repr_type}"
	)


def valid_contact_pairs(coords, seq_sep, threshold):
	n = coords.shape[0]
	idx = torch.arange(n)
	valid = (idx[:, None] < idx[None, :]) & ((idx[:, None] - idx[None, :]).abs() >= seq_sep)
	pairs = torch.nonzero(valid, as_tuple=False)
	dist = torch.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], dim=-1)
	labels = (dist < threshold).long()
	return pairs, labels


class ContactLabelCache:
	def __init__(self, label_dir):
		self.label_dir = label_dir
		self._cache = {}

	def get(self, protein_id, seq_sep, threshold):
		key = (protein_id, seq_sep, threshold)
		if key not in self._cache:
			coords = load_tensor(self.label_dir / protein_id / "coords_clean.pt").float()
			pairs, labels = valid_contact_pairs(coords, seq_sep, threshold)
			self._cache[key] = {
				"coords": coords,
				"pairs": pairs,
				"labels": labels,
				"length": int(coords.shape[0]),
				"n_contacts": int(labels.sum().item()),
				"n_pairs": int(labels.numel()),
				"prevalence": float(labels.float().mean().item()) if labels.numel() else float("nan"),
			}
		return self._cache[key]


def load_contact_probe(path):
	payload = torch.load(path, map_location="cpu")
	model = torch.nn.Linear(int(payload["d_pair"]), 1)
	model.load_state_dict(payload["state_dict"])
	model.eval()
	return {
		"path": path,
		"repr_type": payload["repr_type"],
		"timestep": int(payload["timestep"]),
		"noise_seed": int(payload["noise_seed"]),
		"seq_sep": int(payload.get("seq_sep", 6)),
		"threshold": float(payload.get("contact_threshold_angstrom", 8.0)),
		"mean": payload["mean"].float().view(1, -1),
		"std": payload["std"].float().view(1, -1).clamp_min(1e-6),
		"model": model,
	}


def load_ss_probe(path):
	payload = torch.load(path, map_location="cpu")
	num_classes = int(payload["state_dict"]["weight"].shape[0])
	model = torch.nn.Linear(int(payload["d_single"]), num_classes)
	model.load_state_dict(payload["state_dict"])
	model.eval()
	return {
		"path": path,
		"repr_type": payload["repr_type"],
		"timestep": int(payload["timestep"]),
		"noise_seed": int(payload["noise_seed"]),
		"mean": payload["mean"].float().view(1, -1),
		"std": payload["std"].float().view(1, -1).clamp_min(1e-6),
		"model": model,
		"num_classes": num_classes,
	}


def predict_contact_for_protein(probe, roots, protein_id, device, label_cache):
	label_data = label_cache.get(protein_id, probe["seq_sep"], probe["threshold"])
	pair_tensor = load_tensor(
		repr_path(roots, protein_id, probe["timestep"], probe["repr_type"], probe["noise_seed"])
	).float()
	if pair_tensor.ndim != 3 or pair_tensor.shape[0] != pair_tensor.shape[1]:
		raise ValueError(f"{protein_id}: expected pair tensor [N,N,D], got {tuple(pair_tensor.shape)}")
	if pair_tensor.shape[0] != label_data["length"]:
		raise ValueError(
			f"{protein_id}: pair length {pair_tensor.shape[0]} != coords length {label_data['length']}"
		)
	pairs = label_data["pairs"]
	features = pair_tensor[pairs[:, 0], pairs[:, 1], :]
	features = (features - probe["mean"]) / probe["std"]
	with torch.no_grad():
		scores = probe["model"](features.to(device)).squeeze(-1).cpu().numpy()
	labels = label_data["labels"].numpy()
	auprc = float(average_precision_score(labels, scores)) if labels.sum() > 0 else float("nan")
	return {
		"protein_id": protein_id,
		"timestep": probe["timestep"],
		"repr_type": probe["repr_type"],
		"auprc": auprc,
		"n_contacts": label_data["n_contacts"],
		"n_pairs": label_data["n_pairs"],
		"prevalence": label_data["prevalence"],
	}


def predict_ss_for_protein(probe, roots, protein_id, device, label_dir, ss_class):
	x = load_tensor(
		repr_path(roots, protein_id, probe["timestep"], probe["repr_type"], probe["noise_seed"])
	).float()
	y = load_tensor(label_dir / protein_id / "ss_labels.pt").long()
	if x.ndim != 2:
		raise ValueError(f"{protein_id}: expected single tensor [N,D], got {tuple(x.shape)}")
	if x.shape[0] != y.shape[0]:
		raise ValueError(f"{protein_id}: single length {x.shape[0]} != ss label length {y.shape[0]}")
	x = (x - probe["mean"]) / probe["std"]
	with torch.no_grad():
		logits = probe["model"](x.to(device)).cpu().numpy()
	pred = logits.argmax(axis=1)
	y_np = y.numpy()
	return {
		"protein_id": protein_id,
		"timestep": probe["timestep"],
		"repr_type": probe["repr_type"],
		"macro_f1": float(f1_score(y_np, pred, average="macro")),
		"accuracy": float(accuracy_score(y_np, pred)),
		"n_residues": int(y_np.size),
		"ss_class": ss_class,
	}


def normalize_curve(values):
	values = np.asarray(values, dtype=float)
	baseline = float(np.min(values))
	peak = float(np.max(values))
	denom = peak - baseline
	if not math.isfinite(denom) or abs(denom) < 1e-12:
		return np.zeros_like(values), baseline, peak
	return (values - baseline) / denom, baseline, peak


def estimate_half_timestep(timesteps, values):
	order = np.argsort(-np.asarray(timesteps, dtype=float))
	ts = np.asarray(timesteps, dtype=float)[order]
	vals = np.asarray(values, dtype=float)[order]
	norm, baseline, peak = normalize_curve(vals)
	prev_t = None
	prev_v = None
	thalf = float("nan")
	for curr_t, curr_v in zip(ts, norm):
		if curr_v >= 0.5:
			if prev_t is None:
				thalf = float(curr_t)
			else:
				if abs(curr_v - prev_v) < 1e-12:
					thalf = float(curr_t)
				else:
					fraction = (0.5 - prev_v) / (curr_v - prev_v)
					thalf = float(prev_t + fraction * (curr_t - prev_t))
			break
		prev_t = float(curr_t)
		prev_v = float(curr_v)
	return thalf, baseline, peak


def select_device(name):
	if name == "auto":
		if torch.backends.mps.is_available():
			return torch.device("mps")
		if torch.cuda.is_available():
			return torch.device("cuda")
		return torch.device("cpu")
	return torch.device(name)


def write_summary(out_path, thalf_df, contact_timesteps, ss_timesteps):
	valid = thalf_df.dropna(subset=["contact_thalf", "ss_thalf"]).copy()
	ss_leads = int((valid["ss_thalf"] > valid["contact_thalf"]).sum())
	contact_leads = int((valid["contact_thalf"] > valid["ss_thalf"]).sum())
	ss_class_codes = {"all-alpha": 0, "alpha-beta": 1, "all-beta": 2}
	valid["ss_class_code"] = valid["ss_class"].map(ss_class_codes)

	def sp(x, y):
		mask = np.isfinite(x) & np.isfinite(y)
		if mask.sum() < 2:
			return float("nan"), float("nan")
		stat, pvalue = spearmanr(x[mask], y[mask])
		return float(stat), float(pvalue)

	contact_len_rho, contact_len_p = sp(valid["contact_thalf"].to_numpy(float), valid["length"].to_numpy(float))
	contact_density_rho, contact_density_p = sp(
		valid["contact_thalf"].to_numpy(float), valid["prevalence"].to_numpy(float)
	)
	contact_class_rho, contact_class_p = sp(
		valid["contact_thalf"].to_numpy(float), valid["ss_class_code"].to_numpy(float)
	)

	lines = [
		"Per-protein t-half summary",
		"",
		f"Contact probe timesteps found: {contact_timesteps}",
		f"SS probe timesteps found: {ss_timesteps}",
		"",
		f"Median contact t-half across proteins: {valid['contact_thalf'].median():.3f}",
		f"Median SS t-half across proteins: {valid['ss_thalf'].median():.3f}",
		f"Median difference (SS - contact): {valid['thalf_diff'].median():.3f}",
		f"Proteins where SS_thalf > contact_thalf (SS leads): {ss_leads}",
		f"Proteins where contact_thalf > SS_thalf (contacts lead): {contact_leads}",
		"",
		"Spearman correlations using contact_thalf:",
		f"  length: rho={contact_len_rho:.4f}, p={contact_len_p:.4g}",
		f"  contact density: rho={contact_density_rho:.4f}, p={contact_density_p:.4g}",
		f"  ss_class code (all-alpha=0, alpha-beta=1, all-beta=2): rho={contact_class_rho:.4f}, p={contact_class_p:.4g}",
	]
	out_path.write_text("\n".join(lines) + "\n")


def plot_histogram(thalf_df, out_path):
	valid = thalf_df["thalf_diff"].dropna().to_numpy(float)
	median = float(np.median(valid))
	plt.figure(figsize=(7, 4.5))
	plt.hist(valid, bins=16, color="#4C78A8", edgecolor="white")
	plt.axvline(median, color="#E45756", linestyle="--", linewidth=2, label=f"median = {median:.1f}")
	plt.xlabel("SS t-half - contact t-half")
	plt.ylabel("Number of proteins")
	plt.title("Per-protein t-half difference")
	plt.legend()
	plt.tight_layout()
	plt.savefig(out_path, dpi=220)
	plt.close()


def main():
	parser = argparse.ArgumentParser(description="Per-protein full-timestep evaluation for saved Genie 2 probes.")
	parser.add_argument("--split-file", type=Path, default=Path("outputs/interp/splits.csv"))
	parser.add_argument("--label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument(
		"--original-repr-root",
		type=Path,
		default=Path("genie2_interp_representations/outputs/interp/representations"),
	)
	parser.add_argument(
		"--dense-repr-glob",
		default=str(Path.home() / "Downloads/dense_interp/*/representations"),
	)
	parser.add_argument(
		"--contact-probe-roots",
		default="handoff_outputs/per_protein_contacts/probes,colab_probe_outputs/contact_dense",
	)
	parser.add_argument(
		"--ss-probe-roots",
		default="handoff_outputs/probes_ss,colab_probe_outputs/probes_ss_dense",
	)
	parser.add_argument("--device", default="auto")
	parser.add_argument("--outdir", type=Path, default=Path("handoff_outputs/per_protein_full"))
	args = parser.parse_args()

	device = select_device(args.device)
	print(f"Using device={device}", flush=True)

	splits = load_splits(args.split_file)
	test_df = splits[splits["split"] == "test"].copy()
	test_df = test_df.sort_values("protein_id").reset_index(drop=True)
	test_meta = {
		row.protein_id: {"length": int(row.length), "ss_class": row.ss_class}
		for row in test_df.itertuples(index=False)
	}

	repr_roots = discover_repr_roots(args.original_repr_root, args.dense_repr_glob)
	contact_probe_map = discover_probe_map(parse_csv_paths(args.contact_probe_roots), CONTACT_PATTERN)
	ss_probe_map = discover_probe_map(parse_csv_paths(args.ss_probe_roots), SS_PATTERN)

	if not contact_probe_map:
		raise ValueError("No contact pair_post_transform probes found")
	if not ss_probe_map:
		raise ValueError("No single_final SS probes found")

	print(f"Contact timesteps found: {sorted(contact_probe_map, reverse=True)}", flush=True)
	print(f"SS timesteps found: {sorted(ss_probe_map, reverse=True)}", flush=True)
	print(f"Representation roots: {[str(p) for p in repr_roots]}", flush=True)

	args.outdir.mkdir(parents=True, exist_ok=True)
	label_cache = ContactLabelCache(args.label_dir)

	contact_rows = []
	for timestep, path in sorted(contact_probe_map.items(), reverse=True):
		probe = load_contact_probe(path)
		for protein_id in test_df["protein_id"]:
			contact_rows.append(predict_contact_for_protein(probe, repr_roots, protein_id, device, label_cache))
		print(f"Finished contact timestep={timestep}", flush=True)
	contact_df = pd.DataFrame(contact_rows).sort_values(["protein_id", "timestep"]).reset_index(drop=True)
	contact_df.to_csv(args.outdir / "per_protein_contact_auprc_full.csv", index=False)

	ss_rows = []
	for timestep, path in sorted(ss_probe_map.items(), reverse=True):
		probe = load_ss_probe(path)
		for protein_id in test_df["protein_id"]:
			ss_rows.append(
				predict_ss_for_protein(
					probe,
					repr_roots,
					protein_id,
					device,
					args.label_dir,
					test_meta[protein_id]["ss_class"],
				)
			)
		print(f"Finished SS timestep={timestep}", flush=True)
	ss_df = pd.DataFrame(ss_rows).sort_values(["protein_id", "timestep"]).reset_index(drop=True)
	ss_df.to_csv(args.outdir / "per_protein_ss_macrof1_full.csv", index=False)

	first_contact_probe = load_contact_probe(next(iter(contact_probe_map.values())))
	thalf_rows = []
	for protein_id in test_df["protein_id"]:
		contact_sub = contact_df[contact_df["protein_id"] == protein_id].sort_values("timestep", ascending=False)
		ss_sub = ss_df[ss_df["protein_id"] == protein_id].sort_values("timestep", ascending=False)
		contact_thalf, contact_baseline, contact_peak = estimate_half_timestep(
			contact_sub["timestep"].to_numpy(),
			contact_sub["auprc"].to_numpy(),
		)
		ss_thalf, ss_baseline, ss_peak = estimate_half_timestep(
			ss_sub["timestep"].to_numpy(),
			ss_sub["macro_f1"].to_numpy(),
		)
		contact_meta = label_cache.get(
			protein_id,
			first_contact_probe["seq_sep"],
			first_contact_probe["threshold"],
		)
		thalf_rows.append(
			{
				"protein_id": protein_id,
				"length": test_meta[protein_id]["length"],
				"ss_class": test_meta[protein_id]["ss_class"],
				"n_contacts": contact_meta["n_contacts"],
				"prevalence": contact_meta["prevalence"],
				"contact_baseline": contact_baseline,
				"contact_peak": contact_peak,
				"contact_thalf": contact_thalf,
				"ss_baseline": ss_baseline,
				"ss_peak": ss_peak,
				"ss_thalf": ss_thalf,
				"thalf_diff": ss_thalf - contact_thalf,
			}
		)
	thalf_df = pd.DataFrame(thalf_rows).sort_values("protein_id").reset_index(drop=True)
	thalf_df.to_csv(args.outdir / "per_protein_thalf.csv", index=False)

	write_summary(
		args.outdir / "summary.txt",
		thalf_df,
		sorted(contact_probe_map, reverse=True),
		sorted(ss_probe_map, reverse=True),
	)
	plot_histogram(thalf_df, args.outdir / "thalf_diff_histogram.png")

	meta = {
		"contact_timesteps_found": sorted(contact_probe_map, reverse=True),
		"ss_timesteps_found": sorted(ss_probe_map, reverse=True),
		"repr_roots_used": [str(p) for p in repr_roots],
		"n_test_proteins": int(test_df.shape[0]),
	}
	(args.outdir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
	print(f"Wrote outputs to {args.outdir}", flush=True)


if __name__ == "__main__":
	main()
