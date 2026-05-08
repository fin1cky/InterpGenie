#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score


CONTACT_THRESHOLD_A = 8.0


def parse_int_list(value):
	return [int(part.strip()) for part in value.split(",") if part.strip()]


def load_tensor(path):
	if not path.exists():
		raise FileNotFoundError(path)
	return torch.load(path, map_location="cpu", weights_only=True)


def repr_path(root, protein_id, timestep, repr_type, noise_seed):
	return root / protein_id / f"t{timestep}_s{noise_seed}_{repr_type}.pt"


def load_probe(path):
	payload = torch.load(path, map_location="cpu", weights_only=True)
	required = {"state_dict", "mean", "std", "d_pair", "repr_type", "timestep"}
	missing = sorted(required - set(payload))
	if missing:
		raise ValueError(f"{path}: missing checkpoint keys {missing}")
	return payload


def valid_contact_pairs(coords, seq_sep):
	n = coords.shape[0]
	idx = torch.arange(n)
	valid = (idx[:, None] < idx[None, :]) & ((idx[:, None] - idx[None, :]).abs() >= seq_sep)
	pairs = torch.nonzero(valid, as_tuple=False)
	dist = torch.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], dim=-1)
	labels = (dist < CONTACT_THRESHOLD_A).long()
	return pairs, labels


def predict_scores(pair_tensor, probe_payload, coords, seq_sep):
	if pair_tensor.ndim != 3 or pair_tensor.shape[0] != pair_tensor.shape[1]:
		raise ValueError(f"Expected pair tensor [N, N, D], got {tuple(pair_tensor.shape)}")
	if pair_tensor.shape[-1] != int(probe_payload["d_pair"]):
		raise ValueError(
			f"Pair tensor D={pair_tensor.shape[-1]} does not match probe D={probe_payload['d_pair']}"
		)
	if pair_tensor.shape[0] != coords.shape[0]:
		raise ValueError(
			f"Pair tensor length {pair_tensor.shape[0]} does not match coords length {coords.shape[0]}"
		)

	pairs, labels = valid_contact_pairs(coords, seq_sep)
	features = pair_tensor[pairs[:, 0], pairs[:, 1], :].float()
	mean = probe_payload["mean"].float().view(1, -1)
	std = probe_payload["std"].float().view(1, -1).clamp_min(1e-6)
	features = (features - mean) / std

	model = torch.nn.Linear(int(probe_payload["d_pair"]), 1)
	model.load_state_dict(probe_payload["state_dict"])
	model.eval()
	with torch.no_grad():
		scores = model(features).squeeze(-1).cpu().numpy()
	return pairs, labels.numpy(), scores


def safe_auprc(labels, scores):
	if labels.size == 0 or labels.sum() == 0:
		return float("nan")
	return float(average_precision_score(labels, scores))


def summarize_timestep(repr_dir, protein_id, timestep, repr_type, noise_seed, probe_payload, coords, seq_sep):
	path = repr_path(repr_dir, protein_id, timestep, repr_type, noise_seed)
	tensor = load_tensor(path).float()
	pairs, labels, scores = predict_scores(tensor, probe_payload, coords, seq_sep)
	return {
		"timestep": int(timestep),
		"path": str(path),
		"shape": list(tensor.shape),
		"dtype": str(tensor.dtype),
		"n_pairs": int(labels.size),
		"n_contacts": int(labels.sum()),
		"prevalence": float(labels.mean()) if labels.size else float("nan"),
		"auprc": safe_auprc(labels, scores),
		"score_min": float(np.min(scores)),
		"score_max": float(np.max(scores)),
		"score_mean": float(np.mean(scores)),
	}


def main():
	parser = argparse.ArgumentParser(description="Validate a dense-sampling extraction smoke test with an existing contact probe.")
	parser.add_argument("--probe-path", type=Path, required=True)
	parser.add_argument("--candidate-repr-dir", type=Path, required=True)
	parser.add_argument("--reference-repr-dir", type=Path, required=True)
	parser.add_argument("--label-dir", type=Path, required=True)
	parser.add_argument("--protein-id", required=True)
	parser.add_argument("--candidate-timestep", type=int, default=950)
	parser.add_argument("--reference-timesteps", default="1000,800")
	parser.add_argument("--repr-type", default="pair_post_transform")
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--seq-sep", type=int, default=6)
	parser.add_argument("--out-json", type=Path, default=None)
	args = parser.parse_args()

	probe_payload = load_probe(args.probe_path)
	coords = load_tensor(args.label_dir / args.protein_id / "coords_clean.pt").float()

	reference_timesteps = parse_int_list(args.reference_timesteps)
	if len(reference_timesteps) != 2:
		raise ValueError("--reference-timesteps must contain exactly two timesteps, e.g. 1000,800")

	ref_summaries = [
		summarize_timestep(
			args.reference_repr_dir,
			args.protein_id,
			timestep,
			args.repr_type,
			args.noise_seed,
			probe_payload,
			coords,
			args.seq_sep,
		)
		for timestep in reference_timesteps
	]
	candidate_summary = summarize_timestep(
		args.candidate_repr_dir,
		args.protein_id,
		args.candidate_timestep,
		args.repr_type,
		args.noise_seed,
		probe_payload,
		coords,
		args.seq_sep,
	)

	ref_scores = [summary["auprc"] for summary in ref_summaries]
	result = {
		"protein_id": args.protein_id,
		"repr_type": args.repr_type,
		"probe_path": str(args.probe_path),
		"candidate": candidate_summary,
		"references": ref_summaries,
		"between_reference_scores": (
			min(ref_scores) <= candidate_summary["auprc"] <= max(ref_scores)
			if all(np.isfinite(ref_scores + [candidate_summary["auprc"]]))
			else False
		),
	}

	output = json.dumps(result, indent=2)
	print(output)
	if args.out_json is not None:
		args.out_json.parent.mkdir(parents=True, exist_ok=True)
		args.out_json.write_text(output + "\n")


if __name__ == "__main__":
	main()
