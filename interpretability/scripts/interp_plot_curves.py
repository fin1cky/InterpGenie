#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

default_mpl_config = Path("outputs/interp/cache/matplotlib")
default_mpl_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(default_mpl_config))
default_xdg_cache = Path("outputs/interp/cache/xdg")
default_xdg_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(default_xdg_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def normalize(values):
	baseline = float(values.min())
	best = float(values.max())
	denom = best - baseline
	if abs(denom) < 1e-12:
		return values * 0.0
	return (values - baseline) / denom


def plot_wide_metric(df, value_col, outpath, ylabel, title, repr_order):
	plt.figure(figsize=(7, 4.5))
	for repr_type in repr_order:
		sub = df[df["repr_type"] == repr_type].sort_values("timestep", ascending=False)
		if sub.empty:
			continue
		plt.plot(sub["timestep"], sub[value_col], marker="o", label=repr_type)
	plt.gca().invert_xaxis()
	plt.xlabel("Diffusion timestep")
	plt.ylabel(ylabel)
	plt.title(title)
	plt.legend()
	plt.tight_layout()
	plt.savefig(outpath, dpi=200)
	plt.close()


def plot_summary_wide(ss_metrics, contact_metrics, outpath, outcsv):
	ss = ss_metrics[(ss_metrics["split"] == "test") & (ss_metrics["repr_type"] == "single_final")].copy()
	contacts = contact_metrics[
		(contact_metrics["split"] == "test") & (contact_metrics["repr_type"] == "pair_post_transform")
	].copy()
	ss = ss.sort_values("timestep", ascending=False)
	contacts = contacts.sort_values("timestep", ascending=False)

	ss["score"] = ss["macro_f1"]
	contacts["score"] = contacts["auprc"]
	ss["normalized_score"] = normalize(ss["score"])
	contacts["normalized_score"] = normalize(contacts["score"])
	ss["curve"] = "ss_single_final_macro_f1"
	contacts["curve"] = "contact_pair_post_transform_auprc"

	summary = pd.concat(
		[
			ss[["curve", "timestep", "score", "normalized_score"]],
			contacts[["curve", "timestep", "score", "normalized_score"]],
		],
		ignore_index=True,
	)
	summary.to_csv(outcsv, index=False)

	plt.figure(figsize=(7, 4.5))
	for curve, sub in summary.groupby("curve"):
		sub = sub.sort_values("timestep", ascending=False)
		plt.plot(sub["timestep"], sub["normalized_score"], marker="o", label=curve)
	plt.gca().invert_xaxis()
	plt.xlabel("Diffusion timestep")
	plt.ylabel("Normalized probe score")
	plt.title("Local vs global crystallization")
	plt.legend()
	plt.tight_layout()
	plt.savefig(outpath, dpi=200)
	plt.close()


def run_wide_mode(contact_metrics_path, ss_metrics_path, outdir):
	contact_metrics = pd.read_csv(contact_metrics_path)
	ss_metrics = pd.read_csv(ss_metrics_path)

	contact_curve = contact_metrics[contact_metrics["split"] == "test"].sort_values("timestep", ascending=False)
	ss_curve = ss_metrics[ss_metrics["split"] == "test"].sort_values("timestep", ascending=False)

	contact_curve.to_csv(outdir / "contact_curve.csv", index=False)
	ss_curve.to_csv(outdir / "ss_curve.csv", index=False)

	plot_wide_metric(
		contact_curve,
		"auprc",
		outdir / "contact_crystallization_curve.png",
		"AUPRC",
		"Contact decodability",
		["pair_pre_transform", "pair_post_transform"],
	)
	plot_wide_metric(
		ss_curve,
		"macro_f1",
		outdir / "ss_crystallization_curve.png",
		"Macro-F1",
		"Secondary structure decodability",
		["majority", "single_initial", "single_final"],
	)
	plot_summary_wide(
		ss_metrics,
		contact_metrics,
		outdir / "local_vs_global_summary.png",
		outdir / "local_vs_global_summary.csv",
	)


def metric_curve_legacy(metrics, task, metric, split="test"):
	df = metrics[
		(metrics["task"] == task)
		& (metrics["metric"] == metric)
		& (metrics["split"] == split)
	].copy()
	return df.sort_values("timestep", ascending=False)


def plot_lines_legacy(df, outpath, ylabel, title, repr_order):
	plt.figure(figsize=(7, 4.5))
	for repr_type in repr_order:
		sub = df[df["repr_type"] == repr_type].sort_values("timestep", ascending=False)
		if sub.empty:
			continue
		plt.plot(sub["timestep"], sub["value"], marker="o", label=repr_type)
	plt.gca().invert_xaxis()
	plt.xlabel("Diffusion timestep")
	plt.ylabel(ylabel)
	plt.title(title)
	plt.legend()
	plt.tight_layout()
	plt.savefig(outpath, dpi=200)
	plt.close()


def baseline_value_legacy(metrics, task, repr_type, metric, split="test"):
	sub = metrics[
		(metrics["task"] == task)
		& (metrics["repr_type"] == repr_type)
		& (metrics["metric"] == metric)
		& (metrics["split"] == split)
	]
	if sub.empty:
		return None
	return float(sub["value"].mean())


def plot_summary_legacy(metrics, outpath, outcsv):
	ss = metric_curve_legacy(metrics, "ss", "macro_f1")
	contacts = metric_curve_legacy(metrics, "contacts", "auprc")
	ss_main = ss[ss["repr_type"] == "single_final"].copy()
	contact_main = contacts[contacts["repr_type"] == "pair_post_transform"].copy()

	ss_base = baseline_value_legacy(metrics, "ss", "majority", "macro_f1")
	contact_base = baseline_value_legacy(metrics, "contacts", "contact_rate", "auprc")
	if ss_base is None:
		ss_base = float(ss_main["value"].min())
	if contact_base is None:
		contact_base = float(contact_main["value"].min())

	ss_main["normalized_value"] = (ss_main["value"] - ss_base) / max(float(ss_main["value"].max()) - ss_base, 1e-12)
	contact_main["normalized_value"] = (contact_main["value"] - contact_base) / max(
		float(contact_main["value"].max()) - contact_base, 1e-12
	)
	ss_main["curve"] = "ss_single_final_macro_f1"
	contact_main["curve"] = "contact_pair_post_transform_auprc"
	summary = pd.concat(
		[
			ss_main[["curve", "timestep", "value", "normalized_value"]],
			contact_main[["curve", "timestep", "value", "normalized_value"]],
		],
		ignore_index=True,
	)
	summary.to_csv(outcsv, index=False)

	plt.figure(figsize=(7, 4.5))
	for curve, sub in summary.groupby("curve"):
		sub = sub.sort_values("timestep", ascending=False)
		plt.plot(sub["timestep"], sub["normalized_value"], marker="o", label=curve)
	plt.gca().invert_xaxis()
	plt.xlabel("Diffusion timestep")
	plt.ylabel("Normalized probe score")
	plt.title("Local vs global crystallization")
	plt.legend()
	plt.tight_layout()
	plt.savefig(outpath, dpi=200)
	plt.close()


def run_legacy_mode(metrics_path, outdir):
	metrics = pd.read_csv(metrics_path)

	ss = metric_curve_legacy(metrics, "ss", "macro_f1")
	ss.to_csv(outdir / "ss_curve.csv", index=False)
	plot_lines_legacy(
		ss,
		outdir / "ss_crystallization_curve.png",
		"Macro-F1",
		"Secondary structure decodability",
		["majority", "single_initial", "single_final"],
	)

	contacts = metric_curve_legacy(metrics, "contacts", "auprc")
	contacts.to_csv(outdir / "contact_curve.csv", index=False)
	plot_lines_legacy(
		contacts,
		outdir / "contact_crystallization_curve.png",
		"AUPRC",
		"Contact decodability",
		["contact_rate", "pair_pre_transform", "pair_post_transform"],
	)

	plot_summary_legacy(
		metrics,
		outdir / "local_vs_global_summary.png",
		outdir / "local_vs_global_summary.csv",
	)


def main():
	parser = argparse.ArgumentParser(description="Plot Genie 2 probe crystallization curves.")
	parser.add_argument("--metrics", type=Path, default=None, help="Legacy single metrics file.")
	parser.add_argument("--contact-metrics", type=Path, default=None)
	parser.add_argument("--ss-metrics", type=Path, default=None)
	parser.add_argument("--outdir", type=Path, required=True)
	args = parser.parse_args()

	args.outdir.mkdir(parents=True, exist_ok=True)

	if args.contact_metrics and args.ss_metrics:
		run_wide_mode(args.contact_metrics, args.ss_metrics, args.outdir)
	elif args.metrics:
		run_legacy_mode(args.metrics, args.outdir)
	else:
		raise SystemExit("Provide either --metrics, or both --contact-metrics and --ss-metrics.")

	print(f"Wrote figures to {args.outdir}")


if __name__ == "__main__":
	main()
