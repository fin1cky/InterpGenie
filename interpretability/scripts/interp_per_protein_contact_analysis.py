#!/usr/bin/env python3
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

default_mpl_config = Path("/tmp/codex_interp_mpl")
default_mpl_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(default_mpl_config))
os.environ.setdefault("XDG_CACHE_HOME", str(default_mpl_config))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def load_split_metadata(path):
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
	for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
		if split_sets[left] & split_sets[right]:
			raise ValueError(f"{left} and {right} protein IDs overlap")

	for col in ("length", "ss_class"):
		if col not in df.columns:
			df[col] = np.nan

	metadata = df.copy()
	metadata["protein_id"] = metadata["protein_id"].astype(str)
	metadata = metadata.set_index("protein_id")
	return {
		name: sorted(split_sets[name])
		for name in ("train", "val", "test")
	}, metadata


def repr_path(repr_dir, protein_id, timestep, repr_type, seed):
	return repr_dir / protein_id / f"t{timestep}_s{seed}_{repr_type}.pt"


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


def load_ss_labels(label_dir, protein_id):
	path = label_dir / protein_id / "ss_labels.pt"
	labels = load_tensor(path).long()
	if labels.ndim != 1:
		raise ValueError(f"{protein_id}: expected ss_labels.pt shape [N], got {tuple(labels.shape)}")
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
		oom_tokens = ("out of memory", "mps backend out of memory", "resource exhausted")
		if not any(token in message for token in oom_tokens) or args.batch_size <= args.oom_batch_size:
			raise
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		print(
			f"OOM with batch_size={args.batch_size}; retrying from scratch with "
			f"batch_size={args.oom_batch_size}",
			flush=True,
		)
		return train_once(train_x, train_y, val_x, val_y, d_pair, pos_weight, args, args.oom_batch_size)


def split_metrics(split_name, y, scores, n_proteins, best_epoch):
	y_np = y.numpy()
	return {
		"split": split_name,
		"auprc": safe_auprc(y_np, scores),
		"prevalence": float(y_np.mean()) if y_np.size else float("nan"),
		"n_pairs": int(y_np.size),
		"n_proteins": int(n_proteins),
		"best_epoch": int(best_epoch),
	}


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


def train_probe_for_model(args, split_proteins, metadata, label_cache, repr_type, timestep):
	d_pair = verify_repr_files(args.repr_dir, split_proteins, [timestep], repr_type, args.noise_seed)
	print(f"Verified D_pair={d_pair} for repr_type={repr_type} timestep={timestep}", flush=True)

	train = load_split_dataset(args.repr_dir, split_proteins["train"], timestep, repr_type, args.noise_seed, label_cache)
	val = load_split_dataset(args.repr_dir, split_proteins["val"], timestep, repr_type, args.noise_seed, label_cache)
	test = load_split_dataset(args.repr_dir, split_proteins["test"], timestep, repr_type, args.noise_seed, label_cache)
	pos_weight, n_pos, n_neg = compute_train_pos_weight(split_proteins["train"], label_cache)
	print(
		f"Training {repr_type} timestep={timestep} "
		f"train_pairs={train['y'].numel()} val_pairs={val['y'].numel()} test_pairs={test['y'].numel()} "
		f"pos_weight={pos_weight:.6f} (train positives={n_pos}, train negatives={n_neg})",
		flush=True,
	)

	train["X"], val["X"], test["X"], mean, std = standardize(train["X"], val["X"], test["X"])
	model, best_epoch = train_with_oom_fallback(
		train["X"], train["y"], val["X"], val["y"], d_pair, pos_weight, args
	)

	device = torch.device(args.device)
	train_scores = predict_logits(model, train["X"], device, args.eval_batch_size)
	val_scores = predict_logits(model, val["X"], device, args.eval_batch_size)
	test_scores = predict_logits(model, test["X"], device, args.eval_batch_size)

	pooled_rows = []
	for split_name, data, scores in (
		("train", train, train_scores),
		("val", val, val_scores),
		("test", test, test_scores),
	):
		row = split_metrics(split_name, data["y"], scores, data["n_proteins"], best_epoch)
		row.update({"repr_type": repr_type, "timestep": timestep})
		pooled_rows.append(row)

	per_protein_rows = []
	for protein_id, sl in test["protein_slices"].items():
		label_info = label_cache.get(protein_id)
		protein_labels = test["y"][sl].numpy()
		protein_scores = test_scores[sl]
		meta = metadata.loc[protein_id]
		per_protein_rows.append(
			{
				"protein_id": protein_id,
				"timestep": timestep,
				"repr_type": repr_type,
				"auprc": safe_auprc(protein_labels, protein_scores),
				"n_contacts": int(label_info["n_contacts"]),
				"n_pairs": int(label_info["n_pairs"]),
				"prevalence": float(label_info["prevalence"]),
				"length": int(meta["length"]) if pd.notna(meta["length"]) else int(label_info["length"]),
				"ss_class": meta["ss_class"] if pd.notna(meta["ss_class"]) else "unknown",
				"low_contact_flag": bool(label_info["n_contacts"] < args.min_contacts),
			}
		)

	probe_dir = args.outdir / "probes"
	probe_dir.mkdir(parents=True, exist_ok=True)
	probe_path = probe_dir / f"probe_{repr_type}_t{timestep}.pt"
	save_probe(probe_path, model.cpu(), repr_type, timestep, d_pair, mean, std, pos_weight, best_epoch, args)
	print(f"Wrote {probe_path}", flush=True)
	return pooled_rows, per_protein_rows


def gate_passes(pilot_df, args):
	req = {
		"pair_post_transform": (args.gate_post_low, args.gate_post_high),
		"pair_pre_transform": (args.gate_pre_low, args.gate_pre_high),
	}
	result_rows = []
	passed = True
	for repr_type, (low, high) in req.items():
		sub = pilot_df[(pilot_df["repr_type"] == repr_type) & (pilot_df["split"] == "test")]
		if sub.empty:
			passed = False
			value = np.nan
		else:
			value = float(sub.iloc[0]["auprc"])
			if not (low <= value <= high):
				passed = False
		result_rows.append(
			{
				"repr_type": repr_type,
				"observed_test_auprc": value,
				"gate_low": low,
				"gate_high": high,
				"within_range": bool(low <= value <= high) if not np.isnan(value) else False,
			}
		)

	try:
		post_value = float(
			pilot_df[
				(pilot_df["repr_type"] == "pair_post_transform") & (pilot_df["split"] == "test")
			].iloc[0]["auprc"]
		)
		pre_value = float(
			pilot_df[
				(pilot_df["repr_type"] == "pair_pre_transform") & (pilot_df["split"] == "test")
			].iloc[0]["auprc"]
		)
		order_ok = post_value > pre_value
	except IndexError:
		order_ok = False
	if not order_ok:
		passed = False

	return passed, pd.DataFrame(result_rows), order_ok


def maybe_limit_split(split_proteins, args):
	limits = {
		"train": args.max_train_proteins,
		"val": args.max_val_proteins,
		"test": args.max_test_proteins,
	}
	limited = {}
	for split_name, protein_ids in split_proteins.items():
		limit = limits[split_name]
		limited[split_name] = protein_ids[:limit] if limit else protein_ids
	return limited


def plot_paired_scatter(per_protein_df, outpath, min_contacts):
	sub = per_protein_df[per_protein_df["timestep"] == 800].copy()
	if sub.empty:
		return None
	pre = sub[sub["repr_type"] == "pair_pre_transform"][
		["protein_id", "auprc", "ss_class", "low_contact_flag", "n_contacts"]
	].rename(columns={"auprc": "pre_auprc"})
	post = sub[sub["repr_type"] == "pair_post_transform"][
		["protein_id", "auprc"]
	].rename(columns={"auprc": "post_auprc"})
	merged = pre.merge(post, on="protein_id", how="inner")
	if merged.empty:
		return None

	color_map = {
		"all-alpha": "#1f77b4",
		"all-beta": "#d62728",
		"alpha-beta": "#2ca02c",
		"unknown": "#7f7f7f",
	}
	fig, ax = plt.subplots(figsize=(6.8, 6.2))
	max_val = float(
		max(
			merged["pre_auprc"].max(skipna=True),
			merged["post_auprc"].max(skipna=True),
			0.05,
		)
	)
	limit = min(1.0, max_val + 0.05)
	ax.plot([0.0, limit], [0.0, limit], linestyle="--", color="black", linewidth=1, alpha=0.7)

	high = merged[merged["n_contacts"] >= min_contacts]
	low = merged[merged["n_contacts"] < min_contacts]
	if not low.empty:
		ax.scatter(
			low["pre_auprc"],
			low["post_auprc"],
			s=32,
			color="#bfbfbf",
			alpha=0.45,
			label=f"< {min_contacts} contacts",
			edgecolors="none",
		)

	for ss_class, group in high.groupby("ss_class"):
		ax.scatter(
			group["pre_auprc"],
			group["post_auprc"],
			s=44,
			alpha=0.9,
			label=ss_class,
			color=color_map.get(ss_class, "#7f7f7f"),
			edgecolors="white",
			linewidths=0.4,
		)

	ax.set_xlim(0.0, limit)
	ax.set_ylim(0.0, limit)
	ax.set_xlabel("Per-protein AUPRC: pair_pre_transform at t=800")
	ax.set_ylabel("Per-protein AUPRC: pair_post_transform at t=800")
	ax.set_title("Pair transform advantage at t=800")
	ax.legend(frameon=False, fontsize=8, loc="lower right")
	ax.set_aspect("equal", adjustable="box")
	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close(fig)
	return merged


def plot_pair_post_distribution(per_protein_df, outpath, outcsv, min_contacts, timesteps):
	sub = per_protein_df[
		(per_protein_df["repr_type"] == "pair_post_transform")
		& (per_protein_df["timestep"].isin(timesteps))
		& (per_protein_df["n_contacts"] >= min_contacts)
	].copy()
	if sub.empty:
		return None
	sub["timestep"] = pd.Categorical(sub["timestep"], categories=timesteps, ordered=True)
	sub = sub.sort_values("timestep", ascending=False)
	sub.to_csv(outcsv, index=False)

	series = [sub.loc[sub["timestep"] == timestep, "auprc"].dropna().to_numpy() for timestep in timesteps]
	fig, ax = plt.subplots(figsize=(6.8, 4.4))
	ax.boxplot(series, labels=[str(t) for t in timesteps], showfliers=False)
	ax.set_xlabel("Diffusion timestep")
	ax.set_ylabel("Per-protein AUPRC")
	ax.set_title(f"pair_post_transform per-protein AUPRC (n_contacts >= {min_contacts})")
	ax.set_ylim(0.0, 1.02)
	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close(fig)
	return sub


def load_ss_probe(path):
	ckpt = load_tensor(path)
	d_single = int(ckpt["d_single"])
	model = nn.Linear(d_single, 3)
	model.load_state_dict(ckpt["state_dict"])
	model.eval()
	return {
		"model": model,
		"mean": ckpt["mean"].float().view(1, -1),
		"std": ckpt["std"].float().view(1, -1),
		"repr_type": ckpt["repr_type"],
		"timestep": int(ckpt["timestep"]),
		"noise_seed": int(ckpt.get("noise_seed", 0)),
	}


def per_protein_ss_metrics(args, metadata):
	if args.skip_ss_drop or not args.ss_probe_dir.exists():
		return None
	required = {
		400: args.ss_probe_dir / "probe_single_final_t400.pt",
		10: args.ss_probe_dir / "probe_single_final_t10.pt",
	}
	for path in required.values():
		if not path.exists():
			print(f"Skipping SS-drop analysis; missing {path}", flush=True)
			return None

	probes = {timestep: load_ss_probe(path) for timestep, path in required.items()}
	rows = []
	for protein_id in metadata.index:
		if metadata.loc[protein_id, "split"] != "test":
			continue
		ss_y = load_ss_labels(args.label_dir, protein_id).numpy()
		row = {
			"protein_id": protein_id,
			"length": int(metadata.loc[protein_id, "length"]) if pd.notna(metadata.loc[protein_id, "length"]) else len(ss_y),
			"ss_class": metadata.loc[protein_id, "ss_class"] if pd.notna(metadata.loc[protein_id, "ss_class"]) else "unknown",
		}
		for timestep, probe in probes.items():
			repr_path_single = repr_path(args.repr_dir, protein_id, timestep, "single_final", probe["noise_seed"])
			x = load_tensor(repr_path_single).float()
			if x.ndim != 2:
				raise ValueError(f"{repr_path_single}: expected single tensor [N, D], got {tuple(x.shape)}")
			x = (x - probe["mean"]) / probe["std"]
			with torch.no_grad():
				pred = probe["model"](x).argmax(dim=-1).numpy()
			row[f"single_final_macro_f1_t{timestep}"] = float(f1_score(ss_y, pred, average="macro"))
		row["ss_drop_t400_to_t10"] = row["single_final_macro_f1_t400"] - row["single_final_macro_f1_t10"]
		rows.append(row)
	return pd.DataFrame(rows)


def plot_ss_drop_vs_contact(ss_df, contact_df, outpath, outcsv):
	if ss_df is None or ss_df.empty:
		return None
	contact = contact_df[
		(contact_df["repr_type"] == "pair_post_transform")
		& (contact_df["timestep"] == 800)
	][["protein_id", "auprc", "n_contacts", "low_contact_flag"]].rename(columns={"auprc": "contact_auprc_t800"})
	merged = ss_df.merge(contact, on="protein_id", how="inner")
	if merged.empty:
		return None
	merged.to_csv(outcsv, index=False)

	fig, ax = plt.subplots(figsize=(6.5, 4.8))
	high = merged[~merged["low_contact_flag"]]
	low = merged[merged["low_contact_flag"]]
	if not low.empty:
		ax.scatter(low["ss_drop_t400_to_t10"], low["contact_auprc_t800"], color="#bfbfbf", alpha=0.45, s=30, label="low-contact")
	if not high.empty:
		ax.scatter(high["ss_drop_t400_to_t10"], high["contact_auprc_t800"], color="#1f77b4", alpha=0.85, s=40, label="n_contacts >= threshold")
	ax.set_xlabel("SS drop: macro-F1(single_final, t=400) - macro-F1(single_final, t=10)")
	ax.set_ylabel("Per-protein contact AUPRC at t=800")
	ax.set_title("SS drop vs contact saturation")
	ax.legend(frameon=False, fontsize=8)
	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close(fig)
	return merged


def write_summary(path, args, gate_df, gate_pass, order_ok, pooled_df, per_protein_df, extensions_ran):
	summary = {
		"device": args.device,
		"gate_pass": bool(gate_pass),
		"ordering_ok": bool(order_ok),
		"extensions_ran": bool(extensions_ran),
		"gate": gate_df.to_dict(orient="records"),
		"trained_models": (
			pooled_df[["repr_type", "timestep"]].drop_duplicates().sort_values(["repr_type", "timestep"]).to_dict(orient="records")
		),
		"per_protein_rows": int(len(per_protein_df)),
		"min_contacts_threshold": int(args.min_contacts),
	}
	path.write_text(json.dumps(summary, indent=2))


def main():
	parser = argparse.ArgumentParser(description="Local per-protein contact analysis for Genie 2 contact probes.")
	parser.add_argument("--archive-root", type=Path, default=Path("genie2_interp_representations"))
	parser.add_argument("--repr-dir", type=Path, default=None)
	parser.add_argument("--split-file", type=Path, default=None)
	parser.add_argument("--label-dir", type=Path, default=None)
	parser.add_argument("--outdir", type=Path, default=Path("handoff_outputs/per_protein_contacts"))
	parser.add_argument("--pilot-repr-types", default="pair_pre_transform,pair_post_transform")
	parser.add_argument("--pilot-timesteps", default="800")
	parser.add_argument("--extension-repr-types", default="pair_post_transform")
	parser.add_argument("--extension-timesteps", default="1000,600")
	parser.add_argument("--skip-extension", action="store_true")
	parser.add_argument("--device", default="auto")
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--epochs", type=int, default=30)
	parser.add_argument("--patience", type=int, default=5)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--oom-batch-size", type=int, default=4096)
	parser.add_argument("--eval-batch-size", type=int, default=32768)
	parser.add_argument("--seq-sep", type=int, default=6)
	parser.add_argument("--min-contacts", type=int, default=50)
	parser.add_argument("--gate-post-low", type=float, default=0.65)
	parser.add_argument("--gate-post-high", type=float, default=0.80)
	parser.add_argument("--gate-pre-low", type=float, default=0.20)
	parser.add_argument("--gate-pre-high", type=float, default=0.35)
	parser.add_argument("--ss-probe-dir", type=Path, default=Path("handoff_outputs/probes_ss"))
	parser.add_argument("--skip-ss-drop", action="store_true")
	parser.add_argument("--max-train-proteins", type=int, default=0)
	parser.add_argument("--max-val-proteins", type=int, default=0)
	parser.add_argument("--max-test-proteins", type=int, default=0)
	args = parser.parse_args()

	args.repr_dir = args.repr_dir or args.archive_root / "outputs/interp/representations"
	args.split_file = args.split_file or args.archive_root / "outputs/interp/splits.csv"
	args.label_dir = args.label_dir or args.archive_root / "data/labels"
	args.device = resolve_device(args.device)
	set_seeds(args.seed)

	print(f"Using device={args.device}", flush=True)
	args.outdir.mkdir(parents=True, exist_ok=True)
	fig_dir = args.outdir / "figures"
	fig_dir.mkdir(parents=True, exist_ok=True)

	split_proteins, metadata = load_split_metadata(args.split_file)
	split_proteins = maybe_limit_split(split_proteins, args)
	label_cache = ContactLabelCache(args.label_dir, args.seq_sep)

	pooled_rows = []
	per_protein_rows = []

	for repr_type in parse_csv_strings(args.pilot_repr_types):
		for timestep in parse_csv_ints(args.pilot_timesteps):
			model_pooled_rows, model_per_protein_rows = train_probe_for_model(
				args, split_proteins, metadata, label_cache, repr_type, timestep
			)
			pooled_rows.extend(model_pooled_rows)
			per_protein_rows.extend(model_per_protein_rows)

	pooled_df = pd.DataFrame(pooled_rows)
	per_protein_df = pd.DataFrame(per_protein_rows)
	pooled_df.to_csv(args.outdir / "pooled_retrain_metrics.csv", index=False)
	per_protein_df.to_csv(args.outdir / "per_protein_auprc.csv", index=False)

	gate_pass, gate_df, order_ok = gate_passes(pooled_df, args)
	gate_df["ordering_ok"] = order_ok
	gate_df.to_csv(args.outdir / "pilot_gate.csv", index=False)
	print(gate_df.to_string(index=False), flush=True)
	print(f"Pilot gate pass={gate_pass}", flush=True)

	paired = plot_paired_scatter(per_protein_df, fig_dir / "paired_scatter_t800.png", args.min_contacts)
	if paired is not None:
		paired.to_csv(args.outdir / "paired_scatter_t800.csv", index=False)

	extensions_ran = False
	if gate_pass and not args.skip_extension:
		for repr_type in parse_csv_strings(args.extension_repr_types):
			for timestep in parse_csv_ints(args.extension_timesteps):
				model_pooled_rows, model_per_protein_rows = train_probe_for_model(
					args, split_proteins, metadata, label_cache, repr_type, timestep
				)
				pooled_rows.extend(model_pooled_rows)
				per_protein_rows.extend(model_per_protein_rows)
		pooled_df = pd.DataFrame(pooled_rows)
		per_protein_df = pd.DataFrame(per_protein_rows)
		pooled_df.to_csv(args.outdir / "pooled_retrain_metrics.csv", index=False)
		per_protein_df.to_csv(args.outdir / "per_protein_auprc.csv", index=False)
		plot_pair_post_distribution(
			per_protein_df,
			fig_dir / "pair_post_distribution_selected_timesteps.png",
			args.outdir / "pair_post_distribution_selected_timesteps.csv",
			args.min_contacts,
			[1000, 800, 600],
		)
		extensions_ran = True

	ss_df = per_protein_ss_metrics(args, metadata)
	if ss_df is not None and not ss_df.empty:
		ss_df.to_csv(args.outdir / "per_protein_ss_drop.csv", index=False)
		plot_ss_drop_vs_contact(
			ss_df,
			per_protein_df,
			fig_dir / "ss_drop_vs_contact_t800.png",
			args.outdir / "ss_drop_vs_contact_t800.csv",
		)

	write_summary(
		args.outdir / "run_summary.json",
		args,
		gate_df,
		gate_pass,
		order_ok,
		pooled_df,
		per_protein_df,
		extensions_ran,
	)


if __name__ == "__main__":
	main()
