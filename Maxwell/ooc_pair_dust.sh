#!/bin/bash
# M-E3 variant of ooc_pair.sh with spills on DUST instead of node-local
# /tmp: 11->10 spills are only ~7 GB, and compute-node /tmp proved
# unreliably small (job 23573950 died ENOSPC at map 380/457 on max-wn055).
# Usage: sbatch Maxwell/ooc_pair_dust.sh <rule> <L>
#SBATCH --partition=maxcpu
#SBATCH --job-name=ooc_pair
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=180G

# NB: no `set -u` — conda activate/deactivate hooks reference unset vars
set -eo pipefail
unset LD_PRELOAD
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
cd /data/dust/user/gdian/bootstrap-rules

RULE=${1:?usage: sbatch Maxwell/ooc_pair_dust.sh <rule> <L>}
L=${2:?usage: sbatch Maxwell/ooc_pair_dust.sh <rule> <L>}

SPILL=/data/dust/user/gdian/bootstrap-rules/data/spills_tmp/${SLURM_JOB_ID}
mkdir -p "$SPILL"
trap 'rm -rf "$SPILL"' EXIT

python scripts/ooc_campaign.py "$RULE" "$L" \
    --spill-dir "$SPILL" \
    --out-dir "data/equations/${RULE}_${L}_$((L-1))" \
    --engine nauty --processes 40
