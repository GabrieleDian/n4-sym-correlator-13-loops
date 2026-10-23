#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=rederive_10
#SBATCH --output=${N4_ROOT:-$PWD}/jobs/maxwell/logs/%x_%j.out
#SBATCH --error=${N4_ROOT:-$PWD}/jobs/maxwell/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G

unset LD_PRELOAD
source ${N4_ROOT:-$PWD}/jobs/maxwell/activate_module.sh
cd ${N4_ROOT:-$PWD}

python scripts/run_rederivation.py 10 --md scientific_log/phase4_rederivation/runbook.md
