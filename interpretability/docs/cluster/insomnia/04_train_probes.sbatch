#!/bin/bash
#SBATCH --job-name=interp_train_probes
#SBATCH --partition=pmg1
#SBATCH --account=pmg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=/insomnia001/home/akv2129/genie2/logs/interp_train_probes_%j.out
#SBATCH --error=/insomnia001/home/akv2129/genie2/logs/interp_train_probes_%j.err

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

python scripts/interp_train_probes.py \
  --repr-dir outputs/interp/representations \
  --split-file outputs/interp/splits.csv \
  --label-dir data/labels \
  --outdir outputs/interp/probes \
  --repr-type pair_post_transform,pair_pre_transform \
  --timesteps 1000,800,600,400,200,100,50,25,10,1 \
  --device cuda \
  --epochs 50 \
  --patience 5 \
  --batch-size 16384 \
  --oom-batch-size 4096 \
  --bootstrap-samples 1000 \
  --seed 0
