#!/bin/bash
# M-E4: anchored + joint L = 11 re-derivation from the sharded 11->10
# stores produced by Maxwell/ooc_11.sh (run that first).
#SBATCH --partition=maxcpu
#SBATCH --job-name=rederive_11
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G

# NB: no `set -u` — conda activate/deactivate hooks reference unset vars
set -eo pipefail
unset LD_PRELOAD
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
cd /data/dust/user/gdian/bootstrap-rules

# mode as optional arg: anchored | joint | both (default both). The first
# M-E4 run certified anchored exactly but timed out in the joint residual
# eliminator at 12 h (fixed by integer-normalized dedup in solve_residual).
MODE=${1:-both}

python scripts/rederive_ooc.py 11 \
    --cusp data/equations/cusp_11_10 \
    --triangle data/equations/triangle_11_10 \
    --mode "$MODE"
