#!/bin/bash
#SBATCH --job-name=interp_extract_full
#SBATCH --partition=pmg1
#SBATCH --account=pmg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/insomnia001/home/akv2129/genie2/logs/interp_extract_full_%j.out
#SBATCH --error=/insomnia001/home/akv2129/genie2/logs/interp_extract_full_%j.err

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

python scripts/interp_extract_representations.py \
  --checkpoint "$CHECKPOINT" \
  --config results/base/configuration \
  --pdb-dir data/pdb \
  --label-dir data/labels \
  --split-file outputs/interp/splits.csv \
  --outdir outputs/interp/representations \
  --timesteps 1000,800,600,400,200,100,50,25,10,1 \
  --noise-seeds 0 \
  --batch-size 4 \
  --device cuda \
  --contact-negative-ratio 3 \
  --dtype float16
