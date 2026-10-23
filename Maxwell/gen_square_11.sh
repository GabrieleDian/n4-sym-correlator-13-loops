#!/bin/bash
# Rung-equivalence M-R0: first direct 11->10 square-rule generation +
# substitution validation (closes the Phase-2 gap; K-0/K-3 measurement and
# the L = 11 timing anchor). Streaming shard-parallel, never load_loop(11);
# measured 10->9 on login: 0.93 ms/graph-core => ~7-8 core-h at 11->10,
# well inside short's 4 h on 40 cores.
# Usage: sbatch Maxwell/gen_square_11.sh
#SBATCH --partition=short
#SBATCH --job-name=gen_square_11
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=100G

# NB: no `set -u` — conda activate/deactivate hooks reference unset vars
set -eo pipefail
unset LD_PRELOAD
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
cd /data/dust/user/gdian/bootstrap-rules

python scripts/gen_square_equations.py 11 --engine nauty --processes 40
