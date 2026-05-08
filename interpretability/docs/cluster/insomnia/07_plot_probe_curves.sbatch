#!/bin/bash
#SBATCH --job-name=interp_plot_curves
#SBATCH --partition=pmg1
#SBATCH --account=pmg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/insomnia001/home/akv2129/genie2/logs/interp_plot_curves_%j.out
#SBATCH --error=/insomnia001/home/akv2129/genie2/logs/interp_plot_curves_%j.err

set -euo pipefail

REPO=/insomnia001/home/akv2129/genie2

mkdir -p "${REPO}/logs"
mkdir -p "${REPO}/outputs/interp/cache/matplotlib"
mkdir -p "${REPO}/outputs/interp/cache/xdg"

export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${REPO}/outputs/interp/cache/matplotlib"
export XDG_CACHE_HOME="${REPO}/outputs/interp/cache/xdg"

eval "$(conda shell.bash hook)"
conda activate /insomnia001/home/akv2129/.conda/envs/genie2

cd "${REPO}"

python scripts/interp_plot_curves.py \
  --contact-metrics outputs/interp/probes/metrics.csv \
  --ss-metrics outputs/interp/probes_ss/metrics.csv \
  --outdir outputs/interp/figures
