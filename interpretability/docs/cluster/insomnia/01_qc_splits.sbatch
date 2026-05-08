#!/bin/bash
#SBATCH --job-name=interp_qc_splits
#SBATCH --partition=pmg1
#SBATCH --account=pmg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/insomnia001/home/akv2129/genie2/logs/interp_qc_splits_%j.out
#SBATCH --error=/insomnia001/home/akv2129/genie2/logs/interp_qc_splits_%j.err

set -euo pipefail

REPO=/insomnia001/home/akv2129/genie2
CHECKPOINT=/insomnia001/home/akv2129/genie2_prerelease/genie2_prerelease-newfeatures/results/base/checkpoints/epoch=40.ckpt

mkdir -p "${REPO}/logs"
mkdir -p "${REPO}/outputs/interp/cache/tmp"
mkdir -p "${REPO}/outputs/interp/cache/wandb_data"
mkdir -p "${REPO}/outputs/interp/cache/wandb_cache"

export TMPDIR="${REPO}/outputs/interp/cache/tmp"
export WANDB_DATA_DIR="${REPO}/outputs/interp/cache/wandb_data"
export WANDB_CACHE_DIR="${REPO}/outputs/interp/cache/wandb_cache"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${REPO}/outputs/interp/cache/matplotlib"
export XDG_CACHE_HOME="${REPO}/outputs/interp/cache/xdg"
mkdir -p "${MPLCONFIGDIR}"
mkdir -p "${XDG_CACHE_HOME}"

eval "$(conda shell.bash hook)"
conda activate /insomnia001/home/akv2129/.conda/envs/genie2

cd "${REPO}"

python prepare_labels.py --resume
python scripts/interp_make_splits.py \
  --manifest data/manifest.csv \
  --label-dir data/labels \
  --outdir outputs/interp \
  --seed 0
