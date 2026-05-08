#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CONTACT_COLS = [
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

SS_COLS = [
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


def read_metrics(path, expected_cols):
	df = pd.read_csv(path)
	if df.columns.tolist() != expected_cols:
		raise ValueError(f"{path} columns mismatch.\nExpected: {expected_cols}\nObserved: {df.columns.tolist()}")
	return df


def merge_metrics(old_df, new_df, key_cols):
	overlap = pd.merge(
		old_df[key_cols].drop_duplicates(),
		new_df[key_cols].drop_duplicates(),
		on=key_cols,
		how="inner",
	)
	if not overlap.empty:
		raise ValueError(
			"Old and new metrics overlap on keys:\n"
			f"{overlap.head(20).to_string(index=False)}"
		)
	merged = pd.concat([old_df, new_df], ignore_index=True)
	return merged.sort_values(key_cols).reset_index(drop=True)


def normalize(values):
	values = values.astype(float)
	baseline = float(values.min())
	best = float(values.max())
	denom = best - baseline
	if abs(denom) < 1e-12:
		return values * 0.0
	return (values - baseline) / denom


def estimate_half_timestep(df, value_col):
	sub = df.sort_values("timestep", ascending=False).copy()
	sub["normalized"] = normalize(sub[value_col])
	prev = None
	for row in sub.itertuples(index=False):
		current = float(row.normalized)
		if current >= 0.5:
			if prev is None:
				return float(row.timestep)
			prev_t, prev_v = prev
			curr_t = float(row.timestep)
			curr_v = current
			if abs(curr_v - prev_v) < 1e-12:
				return curr_t
			fraction = (0.5 - prev_v) / (curr_v - prev_v)
			return prev_t + fraction * (curr_t - prev_t)
		prev = (float(row.timestep), current)
	return float(sub["timestep"].iloc[-1])


def build_gap_table(contact_metrics, ss_metrics):
	contact_test = contact_metrics[contact_metrics["split"] == "test"].copy()
	ss_test = ss_metrics[ss_metrics["split"] == "test"].copy()

	post = contact_test[contact_test["repr_type"] == "pair_post_transform"][["timestep", "auprc"]].rename(
		columns={"auprc": "pair_post_transform"}
	)
	pre = contact_test[contact_test["repr_type"] == "pair_pre_transform"][["timestep", "auprc"]].rename(
		columns={"auprc": "pair_pre_transform"}
	)
	single_final = ss_test[ss_test["repr_type"] == "single_final"][["timestep", "macro_f1"]].rename(
		columns={"macro_f1": "single_final_macro_f1"}
	)
	single_initial = ss_test[ss_test["repr_type"] == "single_initial"][["timestep", "macro_f1"]].rename(
		columns={"macro_f1": "single_initial_macro_f1"}
	)

	merged = post.merge(pre, on="timestep").merge(single_final, on="timestep").merge(single_initial, on="timestep")
	merged["contact_transform_gain"] = merged["pair_post_transform"] - merged["pair_pre_transform"]
	merged["single_track_gain"] = merged["single_final_macro_f1"] - merged["single_initial_macro_f1"]
	return merged.sort_values("timestep", ascending=False)


def plot_early_window(contact_metrics, ss_metrics, outpath, outcsv):
	contact = contact_metrics[
		(contact_metrics["split"] == "test") & (contact_metrics["repr_type"] == "pair_post_transform")
	].copy()
	ss = ss_metrics[(ss_metrics["split"] == "test") & (ss_metrics["repr_type"] == "single_final")].copy()

	contact = contact[contact["timestep"] >= 800].sort_values("timestep", ascending=False)
	ss = ss[ss["timestep"] >= 800].sort_values("timestep", ascending=False)
	contact["normalized_score"] = normalize(contact["auprc"])
	ss["normalized_score"] = normalize(ss["macro_f1"])

	window = pd.concat(
		[
			contact.assign(curve="contact_pair_post_transform")[["curve", "timestep", "auprc", "normalized_score"]],
			ss.assign(curve="ss_single_final")[["curve", "timestep", "macro_f1", "normalized_score"]].rename(
				columns={"macro_f1": "auprc"}
			),
		],
		ignore_index=True,
	)
	window = window.rename(columns={"auprc": "score"})
	window.to_csv(outcsv, index=False)

	plt.figure(figsize=(7.2, 4.5))
	for curve, sub in window.groupby("curve"):
		sub = sub.sort_values("timestep", ascending=False)
		label = "pair_post_transform contacts" if "contact" in curve else "single_final SS"
		plt.plot(sub["timestep"], sub["normalized_score"], marker="o", linewidth=2.2, label=label)
	plt.gca().invert_xaxis()
	plt.xlim(1000, 800)
	plt.ylim(-0.02, 1.02)
	plt.xlabel("Diffusion timestep")
	plt.ylabel("Normalized probe score")
	plt.title("Early crystallization window (1000-800)")
	plt.legend()
	plt.tight_layout()
	plt.savefig(outpath, dpi=220)
	plt.close()


def write_summary(contact_metrics, ss_metrics, out_md, out_json):
	contact_test = contact_metrics[contact_metrics["split"] == "test"].copy()
	ss_test = ss_metrics[ss_metrics["split"] == "test"].copy()

	pair_post = contact_test[contact_test["repr_type"] == "pair_post_transform"].sort_values("timestep", ascending=False)
	pair_pre = contact_test[contact_test["repr_type"] == "pair_pre_transform"].sort_values("timestep", ascending=False)
	single_final = ss_test[ss_test["repr_type"] == "single_final"].sort_values("timestep", ascending=False)
	single_initial = ss_test[ss_test["repr_type"] == "single_initial"].sort_values("timestep", ascending=False)

	contact_half = estimate_half_timestep(pair_post[["timestep", "auprc"]], "auprc")
	ss_half = estimate_half_timestep(single_final[["timestep", "macro_f1"]], "macro_f1")

	gap_table = build_gap_table(contact_metrics, ss_metrics)

	def dense_rows(df, value_col):
		return df[df["timestep"].isin([975, 950, 925, 900, 875, 850, 825])][["timestep", value_col]].sort_values(
			"timestep", ascending=False
		)

	summary = {
		"pair_post_test_half_timestep": contact_half,
		"single_final_test_half_timestep": ss_half,
		"dense_pair_post_test": dense_rows(pair_post, "auprc").to_dict("records"),
		"dense_pair_pre_test": dense_rows(pair_pre, "auprc").to_dict("records"),
		"dense_single_final_test": dense_rows(single_final, "macro_f1").to_dict("records"),
		"dense_single_initial_test": dense_rows(single_initial, "macro_f1").to_dict("records"),
		"dense_gap_table": gap_table[gap_table["timestep"].isin([975, 950, 925, 900, 875, 850, 825])].to_dict("records"),
	}
	out_json.write_text(json.dumps(summary, indent=2) + "\n")

	lines = [
		"# Dense Merge Summary",
		"",
		f"- `pair_post_transform` test half-rise timestep: `{contact_half:.1f}`",
		f"- `single_final` test half-rise timestep: `{ss_half:.1f}`",
		"",
		"## Dense Contact Rise (test)",
		"",
	]
	for row in summary["dense_pair_post_test"]:
		lines.append(f"- `t={int(row['timestep'])}`: `{row['auprc']:.6f}`")
	lines.extend(["", "## Dense SS Rise (test)", ""])
	for row in summary["dense_single_final_test"]:
		lines.append(f"- `t={int(row['timestep'])}`: `{row['macro_f1']:.6f}`")
	lines.extend(["", "## Dense Window Gaps", ""])
	for row in summary["dense_gap_table"]:
		lines.append(
			f"- `t={int(row['timestep'])}`: "
			f"contact gain=`{row['contact_transform_gain']:.6f}`, "
			f"single-track gain=`{row['single_track_gain']:.6f}`"
		)
	out_md.write_text("\n".join(lines) + "\n")


def main():
	parser = argparse.ArgumentParser(description="Merge original and dense Colab probe metrics, then summarize the dense window.")
	parser.add_argument("--old-contact", type=Path, required=True)
	parser.add_argument("--new-contact", type=Path, required=True)
	parser.add_argument("--old-ss", type=Path, required=True)
	parser.add_argument("--new-ss", type=Path, required=True)
	parser.add_argument("--outdir", type=Path, required=True)
	args = parser.parse_args()

	args.outdir.mkdir(parents=True, exist_ok=True)

	old_contact = read_metrics(args.old_contact, CONTACT_COLS)
	new_contact = read_metrics(args.new_contact, CONTACT_COLS)
	old_ss = read_metrics(args.old_ss, SS_COLS)
	new_ss = read_metrics(args.new_ss, SS_COLS)

	merged_contact = merge_metrics(old_contact, new_contact, ["repr_type", "timestep", "split"])
	merged_ss = merge_metrics(old_ss, new_ss, ["repr_type", "timestep", "split"])

	contact_path = args.outdir / "merged_contact_metrics.csv"
	ss_path = args.outdir / "merged_ss_metrics.csv"
	merged_contact.to_csv(contact_path, index=False)
	merged_ss.to_csv(ss_path, index=False)

	write_summary(
		merged_contact,
		merged_ss,
		args.outdir / "dense_story_summary.md",
		args.outdir / "dense_story_summary.json",
	)
	plot_early_window(
		merged_contact,
		merged_ss,
		args.outdir / "early_window_local_vs_global.png",
		args.outdir / "early_window_local_vs_global.csv",
	)

	print(f"Wrote merged metrics and summary to {args.outdir}")


if __name__ == "__main__":
	main()
