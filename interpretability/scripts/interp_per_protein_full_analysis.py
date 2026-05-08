#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from torch import nn


CONTACT_THRESHOLD_A = 8.0
DEFAULT_CONTACT_PROBE_DIRS = [
	Path("handoff_outputs/per_protein_contacts/probes"),
	Path("colab_probe_outputs/contact_dense"),
]
DEFAULT_SS_PROBE_DIRS = [
	Path("handoff_outputs/probes_ss"),
	Path("colab_probe_outputs/probes_ss_dense"),
]
DEFAULT_REPR_ROOTS = [
	Path("genie2_interp_representations/outputs/interp/representations"),
]
DEFAULT_DENSE_PARENT = Path.home() / "Downloads" / "dense_interp"


def parse_path_list(value):
	if not value:
		return []
	return [Path(part).expanduser() for part in value.split(",") if part.strip()]


def load_tensor(path):
	if not path.exists():
		raise FileNotFoundError(path)
	return torch.load(path, map_location="cpu", weights_only=True)


def load_split_metadata(path):
	df = pd.read_csv(path)
	required = {"protein_id", "split"}
	if not required.issubset(df.columns):
		raise ValueError(f"{path} must contain columns: {sorted(required)}")
	for col in ("length", "ss_class"):
		if col not in df.columns:
			df[col] = np.nan
	df["protein_id"] = df["protein_id"].astype(str)
	return df


def load_coords(label_dir, protein_id):
	coords = load_tensor(label_dir / protein_id / "coords_clean.pt").float()
	if coords.ndim != 2 or coords.shape[1] != 3:
		raise ValueError(f"{protein_id}: expected coords [N,3], got {tuple(coords.shape)}")
	return coords


def load_ss_labels(label_dir, protein_id):
	labels = load_tensor(label_dir / protein_id / "ss_labels.pt").long()
	if labels.ndim != 1:
		raise ValueError(f"{protein_id}: expected ss labels [N], got {tuple(labels.shape)}")
	return labels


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
			n_pairs = int(labels.numel())
			n_contacts = int(labels.sum().item())
			self._cache[protein_id] = {
				"length": int(coords.shape[0]),
				"pairs": pairs,
				"labels": labels,
				"n_pairs": n_pairs,
				"n_contacts": n_contacts,
				"prevalence": float(n_contacts / n_pairs) if n_pairs else float("nan"),
			}
		return self._cache[protein_id]


def discover_contact_probes(dirs):
	probes = {}
	for probe_dir in dirs:
		if not probe_dir.exists():
			continue
		for path in sorted(probe_dir.glob("probe_pair_post_transform_t*.pt")):
			timestep = int(path.stem.split("_t")[-1])
			probes.setdefault(timestep, path)
	return dict(sorted(probes.items(), reverse=True))


def discover_ss_probes(dirs):
	probes = {}
	for probe_dir in dirs:
		if not probe_dir.exists():
			continue
		for path in sorted(probe_dir.glob("probe_single_final_t*.pt")):
			timestep = int(path.stem.split("_t")[-1])
			probes.setdefault(timestep, path)
	return dict(sorted(probes.items(), reverse=True))


def discover_dense_repr_roots(parent):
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
		self.roots = [root for root in roots if root.exists()]
		self.cache = {}
		self.duplicates = {}

	def resolve(self, protein_id, timestep, repr_type, noise_seed=0):
		key = (protein_id, int(timestep), repr_type, int(noise_seed))
		if key in self.cache:
			return self.cache[key]
		name = f"t{timestep}_s{noise_seed}_{repr_type}.pt"
		matches = []
		for root in self.roots:
			path = root / protein_id / name
			if path.exists():
				matches.append(path)
		if not matches:
			raise FileNotFoundError(f"Missing representation for {key}")
		self.cache[key] = matches[0]
		if len(matches) > 1:
			self.duplicates[key] = matches
		return matches[0]


def load_contact_probe(path):
	ckpt = load_tensor(path)
	d_pair = int(ckpt["d_pair"])
	model = nn.Linear(d_pair, 1)
	model.load_state_dict(ckpt["state_dict"])
	model.eval()
	return {
		"model": model,
		"mean": ckpt["mean"].float().view(1, -1),
		"std": ckpt["std"].float().view(1, -1).clamp_min(1e-6),
		"repr_type": ckpt["repr_type"],
		"timestep": int(ckpt["timestep"]),
		"noise_seed": int(ckpt.get("noise_seed", 0)),
		"seq_sep": int(ckpt.get("seq_sep", 6)),
	}


def load_ss_probe(path):
	ckpt = load_tensor(path)
	d_single = int(ckpt["d_single"])
	model = nn.Linear(d_single, 3)
	model.load_state_dict(ckpt["state_dict"])
	model.eval()
	return {
		"model": model,
		"mean": ckpt["mean"].float().view(1, -1),
		"std": ckpt["std"].float().view(1, -1).clamp_min(1e-6),
		"repr_type": ckpt["repr_type"],
		"timestep": int(ckpt["timestep"]),
		"noise_seed": int(ckpt.get("noise_seed", 0)),
	}


def safe_auprc(y_true, scores):
	y_true = np.asarray(y_true)
	scores = np.asarray(scores)
	if y_true.size == 0 or y_true.sum() == 0:
		return float("nan")
	return float(average_precision_score(y_true, scores))


def run_contact_inference(test_df, label_cache, resolver, contact_probe_paths):
	rows = []
	for timestep, probe_path in contact_probe_paths.items():
		probe = load_contact_probe(probe_path)
		for record in test_df.itertuples(index=False):
			protein_id = str(record.protein_id)
			label_data = label_cache.get(protein_id)
			pair_tensor = load_tensor(
				resolver.resolve(protein_id, timestep, "pair_post_transform", probe["noise_seed"])
			).float()
			if pair_tensor.shape[0] != label_data["length"]:
				raise ValueError(
					f"{protein_id} timestep={timestep}: representation length {pair_tensor.shape[0]} "
					f"!= coords length {label_data['length']}"
				)
			pairs = label_data["pairs"]
			x = pair_tensor[pairs[:, 0], pairs[:, 1], :].float()
			x = (x - probe["mean"]) / probe["std"]
			with torch.no_grad():
				scores = probe["model"](x).squeeze(-1).numpy()
			rows.append(
				{
					"protein_id": protein_id,
					"timestep": int(timestep),
					"repr_type": "pair_post_transform",
					"auprc": safe_auprc(label_data["labels"].numpy(), scores),
					"n_contacts": int(label_data["n_contacts"]),
					"n_pairs": int(label_data["n_pairs"]),
					"prevalence": float(label_data["prevalence"]),
				}
			)
	return pd.DataFrame(rows).sort_values(["protein_id", "timestep"], ascending=[True, False])


def run_ss_inference(test_df, label_dir, resolver, ss_probe_paths):
	rows = []
	for timestep, probe_path in ss_probe_paths.items():
		probe = load_ss_probe(probe_path)
		for record in test_df.itertuples(index=False):
			protein_id = str(record.protein_id)
			y = load_ss_labels(label_dir, protein_id).numpy()
			x = load_tensor(resolver.resolve(protein_id, timestep, "single_final", probe["noise_seed"])).float()
			if x.ndim != 2:
				raise ValueError(f"{protein_id} timestep={timestep}: expected single repr [N,D], got {tuple(x.shape)}")
			x = (x - probe["mean"]) / probe["std"]
			with torch.no_grad():
				pred = probe["model"](x).argmax(dim=-1).numpy()
			rows.append(
				{
					"protein_id": protein_id,
					"timestep": int(timestep),
					"repr_type": "single_final",
					"macro_f1": float(f1_score(y, pred, average="macro")),
					"accuracy": float(accuracy_score(y, pred)),
					"n_residues": int(len(y)),
					"ss_class": str(record.ss_class),
				}
			)
	return pd.DataFrame(rows).sort_values(["protein_id", "timestep"], ascending=[True, False])


def interpolate_half_timestep(sub_df, value_col):
	sub = sub_df.sort_values("timestep", ascending=False).copy()
	values = sub[value_col].astype(float).to_numpy()
	timesteps = sub["timestep"].astype(float).to_numpy()
	if len(values) < 2:
		return float("nan"), float("nan"), float("nan")
	baseline = float(np.nanmin(values))
	peak = float(np.nanmax(values))
	denom = peak - baseline
	if not np.isfinite(denom) or denom <= 1e-12:
		return baseline, peak, float("nan")
	norm = (values - baseline) / denom
	for idx in range(len(norm) - 1):
		v0 = float(norm[idx])
		v1 = float(norm[idx + 1])
		if (v0 <= 0.5 <= v1) or (v0 >= 0.5 >= v1):
			t0 = float(timesteps[idx])
			t1 = float(timesteps[idx + 1])
			if abs(v1 - v0) < 1e-12:
				return baseline, peak, t1
			fraction = (0.5 - v0) / (v1 - v0)
			return baseline, peak, t0 + fraction * (t1 - t0)
	return baseline, peak, float("nan")


def compute_per_protein_thalf(test_df, contact_df, ss_df):
	rows = []
	for record in test_df.itertuples(index=False):
		protein_id = str(record.protein_id)
		contact_sub = contact_df[contact_df["protein_id"] == protein_id]
		ss_sub = ss_df[ss_df["protein_id"] == protein_id]
		contact_baseline, contact_peak, contact_thalf = interpolate_half_timestep(contact_sub, "auprc")
		ss_baseline, ss_peak, ss_thalf = interpolate_half_timestep(ss_sub, "macro_f1")
		n_contacts = int(contact_sub["n_contacts"].iloc[0]) if not contact_sub.empty else np.nan
		rows.append(
			{
				"protein_id": protein_id,
				"length": int(record.length),
				"ss_class": str(record.ss_class),
				"n_contacts": n_contacts,
				"contact_baseline": contact_baseline,
				"contact_peak": contact_peak,
				"contact_thalf": contact_thalf,
				"ss_baseline": ss_baseline,
				"ss_peak": ss_peak,
				"ss_thalf": ss_thalf,
				"thalf_diff": ss_thalf - contact_thalf if np.isfinite(ss_thalf) and np.isfinite(contact_thalf) else np.nan,
			}
		)
	return pd.DataFrame(rows).sort_values("protein_id")


def spearman_safe(x, y):
	mask = np.isfinite(x) & np.isfinite(y)
	if mask.sum() < 3:
		return float("nan"), float("nan")
	corr, p = spearmanr(x[mask], y[mask])
	return float(corr), float(p)


def plot_thalf_hist(thalf_df, outpath):
	values = thalf_df["thalf_diff"].dropna().to_numpy()
	plt.figure(figsize=(7, 4.5))
	plt.hist(values, bins=18, color="#4c72b0", edgecolor="white")
	if values.size:
		median = float(np.median(values))
		plt.axvline(median, color="#dd8452", linestyle="--", linewidth=2, label=f"median={median:.1f}")
		plt.legend()
	plt.xlabel("Per-protein t-half difference (SS - contact)")
	plt.ylabel("Number of proteins")
	plt.title("Distribution of per-protein local-vs-global lead")
	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close()


def write_summary(path, test_df, contact_df, ss_df, thalf_df, contact_timesteps, ss_timesteps, duplicates):
	valid = thalf_df.dropna(subset=["contact_thalf", "ss_thalf", "thalf_diff"]).copy()
	contact_density = (valid["n_contacts"] / valid["length"].clip(lower=1)).to_numpy(dtype=float)
	length = valid["length"].to_numpy(dtype=float)
	contact_thalf = valid["contact_thalf"].to_numpy(dtype=float)
	ss_class_order = ["all-alpha", "alpha-beta", "all-beta"]
	ss_codes = pd.Categorical(valid["ss_class"], categories=ss_class_order, ordered=True).codes.astype(float)

	contact_len_corr, contact_len_p = spearman_safe(contact_thalf, length)
	contact_density_corr, contact_density_p = spearman_safe(contact_thalf, contact_density)
	contact_ss_corr, contact_ss_p = spearman_safe(contact_thalf, ss_codes)

	lines = [
		"Per-protein full inference summary",
		"",
		f"Test proteins: {len(test_df)}",
		f"Available contact timesteps: {contact_timesteps}",
		f"Available SS timesteps: {ss_timesteps}",
		f"Duplicate representation keys resolved by first match: {len(duplicates)}",
		"",
		f"Median contact t-half: {valid['contact_thalf'].median():.3f}",
		f"Median SS t-half: {valid['ss_thalf'].median():.3f}",
		f"Median difference (SS - contact): {valid['thalf_diff'].median():.3f}",
		f"Proteins where SS leads (SS_thalf > contact_thalf): {(valid['thalf_diff'] > 0).sum()}",
		f"Proteins where contacts lead (contact_thalf > SS_thalf): {(valid['thalf_diff'] < 0).sum()}",
		"",
		f"Spearman(contact_thalf, length): rho={contact_len_corr:.4f}, p={contact_len_p:.4g}",
		f"Spearman(contact_thalf, contact_density=n_contacts/length): rho={contact_density_corr:.4f}, p={contact_density_p:.4g}",
		f"Spearman(contact_thalf, ss_class code [all-alpha=0, alpha-beta=1, all-beta=2]): rho={contact_ss_corr:.4f}, p={contact_ss_p:.4g}",
	]
	if len(contact_timesteps) < 17:
		missing = sorted({1000, 975, 950, 925, 900, 875, 850, 825, 800, 600, 400, 200, 100, 50, 25, 10, 1} - set(contact_timesteps), reverse=True)
		lines.extend(["", f"Missing contact checkpoints (not found locally): {missing}"])
	path.write_text("\n".join(lines) + "\n")


def main():
	parser = argparse.ArgumentParser(description="Per-protein full-timestep inference for Genie 2 contact and SS probes.")
	parser.add_argument("--split-file", type=Path, default=Path("genie2_interp_representations/outputs/interp/splits.csv"))
	parser.add_argument("--label-dir", type=Path, default=Path("genie2_interp_representations/data/labels"))
	parser.add_argument("--repr-roots", default="")
	parser.add_argument("--dense-parent", type=Path, default=DEFAULT_DENSE_PARENT)
	parser.add_argument("--contact-probe-dirs", default=",".join(str(p) for p in DEFAULT_CONTACT_PROBE_DIRS))
	parser.add_argument("--ss-probe-dirs", default=",".join(str(p) for p in DEFAULT_SS_PROBE_DIRS))
	parser.add_argument("--outdir", type=Path, default=Path("handoff_outputs/per_protein_full"))
	args = parser.parse_args()

	split_df = load_split_metadata(args.split_file)
	test_df = split_df[split_df["split"] == "test"].copy()
	contact_probe_dirs = parse_path_list(args.contact_probe_dirs)
	ss_probe_dirs = parse_path_list(args.ss_probe_dirs)
	repr_roots = parse_path_list(args.repr_roots) if args.repr_roots else list(DEFAULT_REPR_ROOTS)
	repr_roots.extend(discover_dense_repr_roots(args.dense_parent))
	resolver = RepresentationResolver(repr_roots)
	contact_probe_paths = discover_contact_probes(contact_probe_dirs)
	ss_probe_paths = discover_ss_probes(ss_probe_dirs)

	if not contact_probe_paths:
		raise SystemExit("No contact pair_post_transform probe checkpoints found.")
	if not ss_probe_paths:
		raise SystemExit("No single_final SS probe checkpoints found.")

	args.outdir.mkdir(parents=True, exist_ok=True)
	label_cache = ContactLabelCache(args.label_dir, seq_sep=6)

	contact_df = run_contact_inference(test_df, label_cache, resolver, contact_probe_paths)
	contact_df.to_csv(args.outdir / "per_protein_contact_auprc_full.csv", index=False)

	ss_df = run_ss_inference(test_df, args.label_dir, resolver, ss_probe_paths)
	ss_df.to_csv(args.outdir / "per_protein_ss_macrof1_full.csv", index=False)

	thalf_df = compute_per_protein_thalf(test_df, contact_df, ss_df)
	thalf_df.to_csv(args.outdir / "per_protein_thalf.csv", index=False)

	plot_thalf_hist(thalf_df, args.outdir / "thalf_diff_histogram.png")
	write_summary(
		args.outdir / "summary.txt",
		test_df,
		contact_df,
		ss_df,
		thalf_df,
		sorted(contact_probe_paths.keys(), reverse=True),
		sorted(ss_probe_paths.keys(), reverse=True),
		resolver.duplicates,
	)

	metadata = {
		"contact_probe_dirs": [str(p) for p in contact_probe_dirs if p.exists()],
		"ss_probe_dirs": [str(p) for p in ss_probe_dirs if p.exists()],
		"repr_roots": [str(p) for p in resolver.roots],
		"contact_timesteps": sorted(contact_probe_paths.keys(), reverse=True),
		"ss_timesteps": sorted(ss_probe_paths.keys(), reverse=True),
		"duplicate_repr_keys": {
			f"{protein_id}|{timestep}|{repr_type}|{noise_seed}": [str(p) for p in paths]
			for (protein_id, timestep, repr_type, noise_seed), paths in resolver.duplicates.items()
		},
	}
	(args.outdir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

	print(f"Wrote outputs to {args.outdir}")


if __name__ == "__main__":
	main()
