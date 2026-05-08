#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genie.utils.feat_utils import create_np_features_from_pdb


REQUIRED_LABELS = ("coords_clean.pt", "ss_labels.pt", "contact_labels.pt")


def load_shape(path):
	tensor = torch.load(path, map_location="cpu")
	return tuple(tensor.shape)


def validate_row(row, label_dir, pdb_dir):
	protein_id = row["protein_id"]
	protein_label_dir = label_dir / protein_id
	missing = [
		name for name in REQUIRED_LABELS
		if not (protein_label_dir / name).exists()
	]
	if missing:
		return False, {"protein_id": protein_id, "reason": "missing_labels", "missing": missing}

	pdb_path = pdb_dir / f"{protein_id}.pdb"
	if not pdb_path.exists():
		return False, {"protein_id": protein_id, "reason": "missing_pdb", "missing": [str(pdb_path)]}

	try:
		pdb_features = create_np_features_from_pdb(str(pdb_path))
		pdb_length = int(pdb_features["num_residues"])
		coords_shape = load_shape(protein_label_dir / "coords_clean.pt")
		ss_shape = load_shape(protein_label_dir / "ss_labels.pt")
		contact_shape = load_shape(protein_label_dir / "contact_labels.pt")
	except Exception as exc:
		return False, {"protein_id": protein_id, "reason": "load_error", "error": repr(exc)}

	if len(coords_shape) != 2 or coords_shape[1] != 3:
		return False, {"protein_id": protein_id, "reason": "bad_coords_shape", "shape": coords_shape}
	if len(ss_shape) != 1:
		return False, {"protein_id": protein_id, "reason": "bad_ss_shape", "shape": ss_shape}
	if len(contact_shape) != 2 or contact_shape[0] != contact_shape[1]:
		return False, {"protein_id": protein_id, "reason": "bad_contact_shape", "shape": contact_shape}

	n = coords_shape[0]
	if ss_shape[0] != n or contact_shape != (n, n):
		return False, {
			"protein_id": protein_id,
			"reason": "shape_mismatch",
			"coords_shape": coords_shape,
			"ss_shape": ss_shape,
			"contact_shape": contact_shape,
		}
	if pdb_length != n:
		return False, {
			"protein_id": protein_id,
			"reason": "pdb_label_length_mismatch",
			"pdb_length": pdb_length,
			"label_length": n,
		}
	return True, None


def stratified_70_15_15(df, seed):
	train_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
	train_idx, held_idx = next(train_splitter.split(df, df["ss_class"]))
	train = df.iloc[train_idx].copy()
	held = df.iloc[held_idx].copy()

	held_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
	val_rel_idx, test_rel_idx = next(held_splitter.split(held, held["ss_class"]))
	val = held.iloc[val_rel_idx].copy()
	test = held.iloc[test_rel_idx].copy()

	train["split"] = "train"
	val["split"] = "val"
	test["split"] = "test"
	return pd.concat([train, val, test], ignore_index=True)


def make_qc(valid_df, failures):
	length_mismatches = valid_df[
		pd.to_numeric(valid_df["manifest_length"], errors="coerce").astype("Int64") != valid_df["length"].astype("Int64")
	][["protein_id", "manifest_length", "length"]].to_dict("records")
	qc = {
		"num_valid": int(len(valid_df)),
		"num_failed": int(len(failures)),
		"failures": failures,
		"num_manifest_length_mismatches": int(len(length_mismatches)),
		"manifest_length_mismatches": length_mismatches,
		"split_counts": {},
		"class_counts": {},
		"length_summary": {},
		"resolution_summary": {},
	}
	if "split" in valid_df:
		qc["split_counts"] = {
			str(k): int(v) for k, v in valid_df.groupby("split").size().to_dict().items()
		}
		qc["class_counts"] = {
			f"{split}/{klass}": int(count)
			for (split, klass), count in valid_df.groupby(["split", "ss_class"]).size().to_dict().items()
		}
	lengths = valid_df["length"].astype(int)
	qc["length_summary"] = {
		"min": int(lengths.min()) if len(lengths) else None,
		"max": int(lengths.max()) if len(lengths) else None,
		"mean": float(lengths.mean()) if len(lengths) else None,
	}
	if "resolution" in valid_df:
		resolution = pd.to_numeric(valid_df["resolution"], errors="coerce").dropna()
		qc["resolution_summary"] = {
			"min": float(resolution.min()) if len(resolution) else None,
			"max": float(resolution.max()) if len(resolution) else None,
			"mean": float(resolution.mean()) if len(resolution) else None,
		}
	return qc


def main():
	parser = argparse.ArgumentParser(description="Create protein-level splits for Genie 2 probes.")
	parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
	parser.add_argument("--label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument("--pdb-dir", type=Path, default=Path("data/pdb"))
	parser.add_argument("--outdir", type=Path, default=Path("outputs/interp"))
	parser.add_argument("--seed", type=int, default=0)
	args = parser.parse_args()

	df = pd.read_csv(args.manifest)
	failures = []
	valid_mask = []
	for _, row in df.iterrows():
		ok, failure = validate_row(row, args.label_dir, args.pdb_dir)
		valid_mask.append(ok)
		if failure is not None:
			failures.append(failure)
	valid_df = df.loc[valid_mask].copy()
	if valid_df.empty:
		raise SystemExit("No valid proteins found after QC.")
	valid_df["manifest_length"] = valid_df["length"]
	valid_df["length"] = [
		int(create_np_features_from_pdb(str(args.pdb_dir / f"{protein_id}.pdb"))["num_residues"])
		for protein_id in valid_df["protein_id"]
	]

	split_full = stratified_70_15_15(valid_df, args.seed)
	split_df = split_full[["protein_id", "split", "ss_class", "length"]].sort_values("protein_id")

	args.outdir.mkdir(parents=True, exist_ok=True)
	split_df.to_csv(args.outdir / "splits.csv", index=False)
	qc = make_qc(split_full, failures)
	with open(args.outdir / "dataset_qc.json", "w") as handle:
		json.dump(qc, handle, indent=2)

	print(f"Wrote {args.outdir / 'splits.csv'}")
	print(f"Wrote {args.outdir / 'dataset_qc.json'}")
	print(split_df.groupby(["split", "ss_class"]).size())
	print(split_df.groupby("split").size())


if __name__ == "__main__":
	main()
