#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=coverage
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=19
#SBATCH --mem=300G
#SBATCH --constraint="EPYC&9554"
#
# W-8 — the REQUIRED post-run coverage stage for L >= 11, where the census
# needs a node (L <= 10 runs on the login node in under a minute; the
# L = 10 gate leg Maxwell/gate_w_10.sh runs it inline). Cost: 1.6 core-h at
# L = 12 (job 24363928), minutes at L = 11.
#
# What it decides: whether the run's emitted vector contains every nonzero
# graph of the shipped loop-L data, split into DT-less misses (the
# mandated triangle-closure residue) and non-DT-less misses (a pipeline
# gap — the L = 12 campaign had 4, mechanism OPEN). Runs its own positive
# control; exit status is the verdict.
#
# Usage: sbatch Maxwell/coverage_census.sh <L> <emit.tsv> <tag> [<prototype artifact json>]
#   e.g. sbatch Maxwell/coverage_census.sh 11 data/emit_L11_w5.tsv w5 scientific_log/loop13_programme/prototype_L11_w5.json
unset LD_PRELOAD
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
cd /data/dust/user/gdian/bootstrap-rules
export BOOTSTRAP_RULES_ENGINE=nauty
export PYTHONHASHSEED=0
L=$1; EMIT=$2; TAG=$3; ART=$4
[ -n "$L" ] && [ -f "$EMIT" ] && [ -n "$TAG" ] || { echo "usage: $0 <L> <emit.tsv> <tag> [artifact.json]"; exit 2; }
echo "=== node: $(hostname), L=$L emit=$EMIT tag=$TAG"; date
python scripts/nonzero_digest_census.py --loop="$L" --procs=19 \
    --emit="$EMIT" --positive-control \
    --out="scientific_log/loop13_programme/coverage_L${L}_${TAG}.json" \
    ${ART:+--artifact="$ART"}
RC=$?
date; echo "coverage exit $RC"
sacct -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,AllocCPUS 2>/dev/null || true
exit $RC
