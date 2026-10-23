#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=triangle_10_9
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G

unset LD_PRELOAD
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
cd /data/dust/user/gdian/bootstrap-rules

python scripts/gen_triangle_equations.py 10
