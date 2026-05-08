#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genie.config import Config
from genie.utils.affine_utils import T
from genie.utils.feat_utils import (
	batchify_np_features,
	convert_np_features_to_tensor,
	create_np_features_from_pdb,
)
from genie.utils.geo_utils import compute_frenet_frames


SINGLE_REPRS = ("single_initial", "single_final")
PAIR_REPRS = ("pair_pre_transform", "pair_post_transform")


def parse_int_list(value):
	return [int(x) for x in value.split(",") if x.strip()]


def parse_csv_strings(value):
	return [x.strip() for x in value.split(",") if x.strip()]


def stable_seed(*parts):
	text = "|".join(str(part) for part in parts)
	digest = hashlib.sha256(text.encode("utf-8")).digest()
	return int.from_bytes(digest[:8], "little") % (2**32)


def load_model(args):
	from genie.diffusion.genie import Genie

	config = Config(str(args.config))
	model = Genie.load_from_checkpoint(str(args.checkpoint), config=config)
	model.eval()
	model.to(args.device)
	model.setup_schedule()
	return model


def load_labels(label_dir, protein_id):
	base = label_dir / protein_id
	ss = torch.load(base / "ss_labels.pt", map_location="cpu").long()
	contacts = torch.load(base / "contact_labels.pt", map_location="cpu").long()
	return ss, contacts


def make_features(pdb_dir, label_dir, protein_id):
	pdb_path = pdb_dir / f"{protein_id}.pdb"
	if not pdb_path.exists():
		raise FileNotFoundError(f"Missing PDB for {protein_id}: {pdb_path}")

	np_features = create_np_features_from_pdb(str(pdb_path))
	np_features["fixed_sequence_mask"][:] = False
	np_features["fixed_structure_mask"][:, :] = False
	np_features["interface_mask"][:] = False

	ss, contacts = load_labels(label_dir, protein_id)
	n = int(np_features["num_residues"])
	if ss.shape != (n,):
		raise ValueError(f"{protein_id}: PDB length {n} != ss shape {tuple(ss.shape)}")
	if contacts.shape != (n, n):
		raise ValueError(f"{protein_id}: PDB length {n} != contact shape {tuple(contacts.shape)}")
	return np_features, ss, contacts


def iter_batches(records, pdb_dir, label_dir, batch_size):
	for start in range(0, len(records), batch_size):
		chunk = records[start:start + batch_size]
		features = []
		labels = []
		for record in chunk:
			np_features, ss, contacts = make_features(pdb_dir, label_dir, record["protein_id"])
			features.append(np_features)
			labels.append({"ss": ss, "contacts": contacts})
		yield chunk, features, labels


def corrupt_features(model, features, timestep, noise_seed, device):
	x0 = features["atom_positions"]
	generator = torch.Generator(device=device)
	generator.manual_seed(stable_seed("noise", timestep, noise_seed))
	eps = torch.randn(x0.shape, generator=generator, device=device, dtype=x0.dtype)
	eps = eps * features["residue_mask"].unsqueeze(-1)

	sqrt_ab = model.sqrt_alphas_cumprod[timestep].view(1, 1, 1)
	sqrt_1mab = model.sqrt_one_minus_alphas_cumprod[timestep].view(1, 1, 1)
	x_t = sqrt_ab * x0 + sqrt_1mab * eps
	x_t = x_t * features["residue_mask"].unsqueeze(-1)
	rots_t = compute_frenet_frames(
		x_t,
		features["chain_index"],
		features["residue_mask"],
	)
	return T(rots_t, x_t)


def valid_contact_indices(contacts, ratio, seed_parts):
	n = contacts.shape[0]
	idx = torch.arange(n)
	valid = (idx[:, None] < idx[None, :]) & ((idx[:, None] - idx[None, :]).abs() >= 6)
	pos = torch.nonzero(valid & contacts.bool(), as_tuple=False)
	neg = torch.nonzero(valid & ~contacts.bool(), as_tuple=False)
	if pos.numel() == 0:
		return pos[:, 0], pos[:, 1]

	n_neg = min(int(pos.shape[0] * ratio), int(neg.shape[0]))
	if n_neg > 0:
		generator = torch.Generator(device="cpu")
		generator.manual_seed(stable_seed("contact-negatives", *seed_parts))
		perm = torch.randperm(neg.shape[0], generator=generator)[:n_neg]
		pairs = torch.cat([pos, neg[perm]], dim=0)
	else:
		pairs = pos
	return pairs[:, 0], pairs[:, 1]


def append_single(accum, repr_type, tensor, ss, record, timestep, noise_seed, dtype):
	n = int(record["length"])
	x = tensor[:n].detach().cpu()
	if dtype == "float16":
		x = x.half()
	else:
		x = x.float()
	accum[repr_type]["X"].append(x)
	accum[repr_type]["y"].append(ss)
	accum[repr_type]["protein_id"].extend([record["protein_id"]] * n)
	accum[repr_type]["residue_index"].append(torch.arange(n, dtype=torch.long))
	accum[repr_type]["split"].extend([record["split"]] * n)


def append_contacts(accum, repr_type, tensor, contacts, record, timestep, noise_seed, ratio, dtype):
	i, j = valid_contact_indices(
		contacts,
		ratio,
		(record["protein_id"], timestep, noise_seed),
	)
	if i.numel() == 0:
		return
	x = 0.5 * (tensor[i, j, :] + tensor[j, i, :])
	x = x.detach().cpu()
	if dtype == "float16":
		x = x.half()
	else:
		x = x.float()
	y = contacts[i, j].long()
	n_pairs = int(i.numel())
	accum[repr_type]["X"].append(x)
	accum[repr_type]["y"].append(y)
	accum[repr_type]["protein_id"].extend([record["protein_id"]] * n_pairs)
	accum[repr_type]["i"].append(i.long())
	accum[repr_type]["j"].append(j.long())
	accum[repr_type]["split"].extend([record["split"]] * n_pairs)


def append_noisy_distance(accum, coords, contacts, record, timestep, noise_seed, ratio):
	i, j = valid_contact_indices(
		contacts,
		ratio,
		(record["protein_id"], timestep, noise_seed),
	)
	if i.numel() == 0:
		return
	coords = coords.detach().cpu()
	dist = torch.linalg.norm(coords[i] - coords[j], dim=-1)
	y = contacts[i, j].long()
	n_pairs = int(i.numel())
	accum["score"].append(-dist.float())
	accum["y"].append(y)
	accum["protein_id"].extend([record["protein_id"]] * n_pairs)
	accum["i"].append(i.long())
	accum["j"].append(j.long())
	accum["split"].extend([record["split"]] * n_pairs)


def empty_single_accum():
	return {
		repr_type: {"X": [], "y": [], "protein_id": [], "residue_index": [], "split": []}
		for repr_type in SINGLE_REPRS
	}


def empty_contact_accum():
	return {
		repr_type: {"X": [], "y": [], "protein_id": [], "i": [], "j": [], "split": []}
		for repr_type in PAIR_REPRS
	}


def empty_noisy_distance_accum():
	return {"score": [], "y": [], "protein_id": [], "i": [], "j": [], "split": []}


def cat_or_empty(parts, trailing_shape, dtype):
	if parts:
		return torch.cat(parts, dim=0)
	return torch.empty((0, *trailing_shape), dtype=dtype)


def save_single_shard(outdir, accum, repr_type, timestep, noise_seed, dtype):
	outdir.mkdir(parents=True, exist_ok=True)
	data = accum[repr_type]
	x_dtype = torch.float16 if dtype == "float16" else torch.float32
	shard = {
		"X": cat_or_empty(data["X"], (384,), x_dtype),
		"y": cat_or_empty(data["y"], (), torch.long),
		"protein_id": data["protein_id"],
		"residue_index": cat_or_empty(data["residue_index"], (), torch.long),
		"split": data["split"],
		"timestep": timestep,
		"noise_seed": noise_seed,
		"repr_type": repr_type,
	}
	path = outdir / f"timestep={timestep}_seed={noise_seed}_repr={repr_type}.pt"
	torch.save(shard, path)
	return path, int(shard["X"].shape[0])


def save_contact_shard(outdir, accum, repr_type, timestep, noise_seed, dtype):
	outdir.mkdir(parents=True, exist_ok=True)
	data = accum[repr_type]
	x_dtype = torch.float16 if dtype == "float16" else torch.float32
	shard = {
		"X": cat_or_empty(data["X"], (128,), x_dtype),
		"y": cat_or_empty(data["y"], (), torch.long),
		"protein_id": data["protein_id"],
		"i": cat_or_empty(data["i"], (), torch.long),
		"j": cat_or_empty(data["j"], (), torch.long),
		"split": data["split"],
		"timestep": timestep,
		"noise_seed": noise_seed,
		"repr_type": repr_type,
	}
	path = outdir / f"timestep={timestep}_seed={noise_seed}_repr={repr_type}.pt"
	torch.save(shard, path)
	return path, int(shard["X"].shape[0])


def save_noisy_distance_shard(outdir, accum, timestep, noise_seed):
	outdir.mkdir(parents=True, exist_ok=True)
	shard = {
		"score": cat_or_empty(accum["score"], (), torch.float),
		"y": cat_or_empty(accum["y"], (), torch.long),
		"protein_id": accum["protein_id"],
		"i": cat_or_empty(accum["i"], (), torch.long),
		"j": cat_or_empty(accum["j"], (), torch.long),
		"split": accum["split"],
		"timestep": timestep,
		"noise_seed": noise_seed,
		"repr_type": "noisy_distance",
	}
	path = outdir / f"timestep={timestep}_seed={noise_seed}_repr=noisy_distance.pt"
	torch.save(shard, path)
	return path, int(shard["score"].shape[0])


def cast_full_tensor(tensor, dtype):
	tensor = tensor.detach().cpu()
	if dtype == "float16":
		return tensor.half()
	if dtype == "float32":
		return tensor.float()
	raise ValueError(f"Unsupported dtype: {dtype}")


def expected_full_tensor_paths(outdir, protein_id, timestep, noise_seed):
	protein_dir = outdir / protein_id
	return {
		"protein_dir": protein_dir,
		"single_initial": protein_dir / f"t{timestep}_s{noise_seed}_single_initial.pt",
		"single_final": protein_dir / f"t{timestep}_s{noise_seed}_single_final.pt",
		"pair_pre_transform": protein_dir / f"t{timestep}_s{noise_seed}_pair_pre_transform.pt",
		"pair_post_transform": protein_dir / f"t{timestep}_s{noise_seed}_pair_post_transform.pt",
		"meta": protein_dir / "meta.json",
	}


def full_tensor_payload_exists(outdir, protein_id, timestep, noise_seed):
	paths = expected_full_tensor_paths(outdir, protein_id, timestep, noise_seed)
	return all(
		paths[name].exists()
		for name in ("single_initial", "single_final", "pair_pre_transform", "pair_post_transform")
	)


def save_full_tensors(outdir, records, labels, reps, timestep, noise_seed, dtype):
	for batch_idx, record in enumerate(records):
		n = int(record["length"])
		paths = expected_full_tensor_paths(outdir, record["protein_id"], timestep, noise_seed)
		protein_dir = paths["protein_dir"]
		protein_dir.mkdir(parents=True, exist_ok=True)
		torch.save(cast_full_tensor(reps["single_initial"][batch_idx, :n], dtype), paths["single_initial"])
		torch.save(cast_full_tensor(reps["single_final"][batch_idx, :n], dtype), paths["single_final"])
		torch.save(cast_full_tensor(reps["pair_pre_transform"][batch_idx, :n, :n], dtype), paths["pair_pre_transform"])
		torch.save(cast_full_tensor(reps["pair_post_transform"][batch_idx, :n, :n], dtype), paths["pair_post_transform"])
		with open(paths["meta"], "w") as handle:
			json.dump({
				"protein_id": record["protein_id"],
				"length": n,
				"split": record["split"],
				"ss_class": record["ss_class"],
			}, handle, indent=2)


def write_manifest_row(writer, handle, row):
	writer.writerow(row)
	handle.flush()


def filter_records(records, protein_ids):
	if not protein_ids:
		return records
	selected = set(protein_ids)
	filtered = [record for record in records if record["protein_id"] in selected]
	missing = sorted(selected - {record["protein_id"] for record in filtered})
	if missing:
		raise ValueError(f"Requested protein IDs missing from split file: {missing[:10]}")
	return filtered


def run_full_tensor_batch(model, args, batch_records, np_features, batch_labels, timestep, noise_seed, manifest_writer, manifest_handle):
	start = time.perf_counter()
	try:
		tensor_features = convert_np_features_to_tensor(
			batchify_np_features(np_features),
			args.device,
		)
		timesteps_tensor = torch.full(
			(len(batch_records),),
			timestep,
			dtype=torch.int,
			device=args.device,
		)
		ts = corrupt_features(model, tensor_features, timestep, noise_seed, args.device)
		with torch.no_grad():
			reps = model.model.extract_representations(ts, timesteps_tensor, tensor_features)
		save_full_tensors(args.outdir, batch_records, batch_labels, reps, timestep, noise_seed, args.dtype)
	except Exception as exc:
		if len(batch_records) > 1:
			for record, np_feature, label in zip(batch_records, np_features, batch_labels):
				run_full_tensor_batch(
					model,
					args,
					[record],
					[np_feature],
					[label],
					timestep,
					noise_seed,
					manifest_writer,
					manifest_handle,
				)
			return
		record = batch_records[0]
		write_manifest_row(
			manifest_writer,
			manifest_handle,
			{
				"protein_id": record["protein_id"],
				"timestep": timestep,
				"noise_seed": noise_seed,
				"status": "failed",
				"elapsed_seconds": f"{time.perf_counter() - start:.3f}",
				"error_message": str(exc),
				"split": record["split"],
				"length": int(record["length"]),
				"ss_class": record["ss_class"],
			},
		)
		return

	elapsed = time.perf_counter() - start
	for record in batch_records:
		write_manifest_row(
			manifest_writer,
			manifest_handle,
			{
				"protein_id": record["protein_id"],
				"timestep": timestep,
				"noise_seed": noise_seed,
				"status": "done",
				"elapsed_seconds": f"{elapsed / max(len(batch_records), 1):.3f}",
				"error_message": "",
				"split": record["split"],
				"length": int(record["length"]),
				"ss_class": record["ss_class"],
			},
		)


def run_full_tensor_extraction(args, records, model):
	if args.manifest_dir is None:
		args.manifest_dir = args.outdir / "manifests"
	args.manifest_dir.mkdir(parents=True, exist_ok=True)
	args.outdir.mkdir(parents=True, exist_ok=True)

	timesteps = parse_int_list(args.timesteps)
	noise_seeds = parse_int_list(args.noise_seeds)
	for timestep in timesteps:
		for noise_seed in noise_seeds:
			manifest_path = args.manifest_dir / f"t{timestep}_s{noise_seed}_manifest.csv"
			with open(manifest_path, "w", newline="") as handle:
				fieldnames = [
					"protein_id",
					"timestep",
					"noise_seed",
					"status",
					"elapsed_seconds",
					"error_message",
					"split",
					"length",
					"ss_class",
				]
				writer = csv.DictWriter(handle, fieldnames=fieldnames)
				writer.writeheader()

				pending_records = []
				pending_features = []
				pending_labels = []
				done_count = 0
				skipped_count = 0
				failed_count = 0

				for idx, record in enumerate(records, start=1):
					start = time.perf_counter()
					if args.skip_existing_full_tensors and full_tensor_payload_exists(
						args.outdir, record["protein_id"], timestep, noise_seed
					):
						skipped_count += 1
						write_manifest_row(
							writer,
							handle,
							{
								"protein_id": record["protein_id"],
								"timestep": timestep,
								"noise_seed": noise_seed,
								"status": "skipped_existing",
								"elapsed_seconds": f"{time.perf_counter() - start:.3f}",
								"error_message": "",
								"split": record["split"],
								"length": int(record["length"]),
								"ss_class": record["ss_class"],
							},
						)
						if idx % args.log_every == 0:
							print(
								f"timestep={timestep} processed={idx}/{len(records)} "
								f"done={done_count} skipped={skipped_count} failed={failed_count}",
								flush=True,
							)
						continue

					try:
						np_feature, ss, contacts = make_features(args.pdb_dir, args.label_dir, record["protein_id"])
					except Exception as exc:
						failed_count += 1
						write_manifest_row(
							writer,
							handle,
							{
								"protein_id": record["protein_id"],
								"timestep": timestep,
								"noise_seed": noise_seed,
								"status": "failed",
								"elapsed_seconds": f"{time.perf_counter() - start:.3f}",
								"error_message": str(exc),
								"split": record["split"],
								"length": int(record["length"]),
								"ss_class": record["ss_class"],
							},
						)
						if idx % args.log_every == 0:
							print(
								f"timestep={timestep} processed={idx}/{len(records)} "
								f"done={done_count} skipped={skipped_count} failed={failed_count}",
								flush=True,
							)
						continue

					pending_records.append(record)
					pending_features.append(np_feature)
					pending_labels.append({"ss": ss, "contacts": contacts})

					if len(pending_records) >= args.batch_size:
						before = done_count
						run_full_tensor_batch(
							model,
							args,
							pending_records,
							pending_features,
							pending_labels,
							timestep,
							noise_seed,
							writer,
							handle,
						)
						for pending_record in pending_records:
							if full_tensor_payload_exists(args.outdir, pending_record["protein_id"], timestep, noise_seed):
								done_count += 1
							else:
								failed_count += 1
						pending_records = []
						pending_features = []
						pending_labels = []

					if idx % args.log_every == 0:
						print(
							f"timestep={timestep} processed={idx}/{len(records)} "
							f"done={done_count} skipped={skipped_count} failed={failed_count}",
							flush=True,
						)

				if pending_records:
					run_full_tensor_batch(
						model,
						args,
						pending_records,
						pending_features,
						pending_labels,
						timestep,
						noise_seed,
						writer,
						handle,
					)
					for pending_record in pending_records:
						if full_tensor_payload_exists(args.outdir, pending_record["protein_id"], timestep, noise_seed):
							done_count += 1
						else:
							failed_count += 1

			print(
				f"Finished full-tensor extraction timestep={timestep} seed={noise_seed} "
				f"done={done_count} skipped={skipped_count} failed={failed_count}",
				flush=True,
			)


def run_extraction(args):
	timesteps = parse_int_list(args.timesteps)
	noise_seeds = parse_int_list(args.noise_seeds)
	if any(t < 1 or t > 1000 for t in timesteps):
		raise ValueError("All timesteps must satisfy 1 <= t <= 1000")

	splits = pd.read_csv(args.split_file)
	records = splits.to_dict("records")
	records = filter_records(records, parse_csv_strings(args.protein_ids))
	if args.max_proteins is not None:
		records = records[:args.max_proteins]
	if not records:
		raise ValueError("No proteins selected for extraction.")

	model = load_model(args)
	args.outdir.mkdir(parents=True, exist_ok=True)
	manifest_rows = []

	if args.save_full_tensors:
		run_full_tensor_extraction(args, records, model)
		return

	for timestep in timesteps:
		for noise_seed in noise_seeds:
			single_accum = empty_single_accum()
			contact_accum = empty_contact_accum()
			noisy_distance_accum = empty_noisy_distance_accum()

			for batch_records, np_features, batch_labels in iter_batches(
				records, args.pdb_dir, args.label_dir, args.batch_size
			):
				tensor_features = convert_np_features_to_tensor(
					batchify_np_features(np_features),
					args.device,
				)
				timesteps_tensor = torch.full(
					(len(batch_records),),
					timestep,
					dtype=torch.int,
					device=args.device,
				)
				ts = corrupt_features(model, tensor_features, timestep, noise_seed, args.device)
				with torch.no_grad():
					reps = model.model.extract_representations(ts, timesteps_tensor, tensor_features)

				for batch_idx, record in enumerate(batch_records):
					ss = batch_labels[batch_idx]["ss"]
					contacts = batch_labels[batch_idx]["contacts"]
					append_single(
						single_accum,
						"single_initial",
						reps["single_initial"][batch_idx],
						ss,
						record,
						timestep,
						noise_seed,
						args.dtype,
					)
					append_single(
						single_accum,
						"single_final",
						reps["single_final"][batch_idx],
						ss,
						record,
						timestep,
						noise_seed,
						args.dtype,
					)
					append_contacts(
						contact_accum,
						"pair_pre_transform",
						reps["pair_pre_transform"][batch_idx],
						contacts,
						record,
						timestep,
						noise_seed,
						args.contact_negative_ratio,
						args.dtype,
					)
					append_contacts(
						contact_accum,
						"pair_post_transform",
						reps["pair_post_transform"][batch_idx],
						contacts,
						record,
						timestep,
						noise_seed,
						args.contact_negative_ratio,
						args.dtype,
					)
					append_noisy_distance(
						noisy_distance_accum,
						ts.trans[batch_idx, :int(record["length"])],
						contacts,
						record,
						timestep,
						noise_seed,
						args.contact_negative_ratio,
					)

			if args.save_full_tensors:
				continue

			for repr_type in SINGLE_REPRS:
				path, rows = save_single_shard(args.outdir / "ss", single_accum, repr_type, timestep, noise_seed, args.dtype)
				manifest_rows.append({
					"task": "ss",
					"repr_type": repr_type,
					"timestep": timestep,
					"noise_seed": noise_seed,
					"rows": rows,
					"path": str(path),
				})
			for repr_type in PAIR_REPRS:
				path, rows = save_contact_shard(args.outdir / "contacts", contact_accum, repr_type, timestep, noise_seed, args.dtype)
				manifest_rows.append({
					"task": "contacts",
					"repr_type": repr_type,
					"timestep": timestep,
					"noise_seed": noise_seed,
					"rows": rows,
					"path": str(path),
				})
			path, rows = save_noisy_distance_shard(args.outdir / "baselines", noisy_distance_accum, timestep, noise_seed)
			manifest_rows.append({
				"task": "contacts",
				"repr_type": "noisy_distance",
				"timestep": timestep,
				"noise_seed": noise_seed,
				"rows": rows,
				"path": str(path),
			})
			print(f"Finished timestep={timestep} seed={noise_seed}")

	if not args.save_full_tensors:
		metadata_dir = args.outdir / "metadata"
		metadata_dir.mkdir(parents=True, exist_ok=True)
		with open(metadata_dir / "extraction_manifest.csv", "w", newline="") as handle:
			writer = csv.DictWriter(handle, fieldnames=["task", "repr_type", "timestep", "noise_seed", "rows", "path"])
			writer.writeheader()
			writer.writerows(manifest_rows)


def main():
	parser = argparse.ArgumentParser(description="Extract Genie 2 representations for linear probes.")
	parser.add_argument("--checkpoint", type=Path, required=True)
	parser.add_argument("--config", type=Path, required=True)
	parser.add_argument("--pdb-dir", type=Path, default=Path("data/pdb"))
	parser.add_argument("--label-dir", type=Path, default=Path("data/labels"))
	parser.add_argument("--split-file", type=Path, required=True)
	parser.add_argument("--outdir", type=Path, required=True)
	parser.add_argument("--timesteps", default="1000,800,600,400,200,100,50,25,10,1")
	parser.add_argument("--noise-seeds", default="0")
	parser.add_argument("--batch-size", type=int, default=4)
	parser.add_argument("--max-proteins", type=int, default=None)
	parser.add_argument("--protein-ids", default="")
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--contact-negative-ratio", type=float, default=3.0)
	parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
	parser.add_argument("--save-full-tensors", action="store_true")
	parser.add_argument("--skip-existing-full-tensors", action="store_true")
	parser.add_argument("--manifest-dir", type=Path, default=None)
	parser.add_argument("--log-every", type=int, default=25)
	args = parser.parse_args()

	if args.device == "cuda" and not torch.cuda.is_available():
		raise SystemExit("CUDA was requested but is not available.")
	run_extraction(args)


if __name__ == "__main__":
	main()
