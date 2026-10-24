#!/bin/bash
# Decode the published planar-graph data of arXiv:2503.15593 for the large loops (11, 12) and compare the resulting
# parquet files row by row with reference ones (--compare). Submit from the repository root (a frozen checkout):
#   sbatch jobs/fetch_published_check.sh <reference parquet dir>
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --job-name=fetch-published
#SBATCH --output=logs/%x_%j.out
REF=${1:?reference parquet dir}
cd "$SLURM_SUBMIT_DIR" || exit 1
source jobs/maxwell/activate_module.sh
module load mathematica/14.3
W=${N4_WORK:-$PWD/work}/fetch_published_$SLURM_JOB_ID
mkdir -p $W/src $W/dec $W/out
URL=https://huggingface.co/datasets/shicanxin/correlator_12loops/resolve/main/local_data
for L in 11 12; do curl -sSfL -o $W/src/planar_graph_data_$L.txt $URL/planar_graph_data_$L.txt || exit 2; done
sha256sum $W/src/*
/usr/bin/time -v math -noprompt -script scripts/decode_published.wl $W/src $W/dec 11 12 2> $W/decode.time \
    || { echo "decode FAILED"; exit 1; }
grep -E 'Elapsed|Maximum resident' $W/decode.time
python scripts/published_to_parquet.py $W/dec 11 12 --out=$W/out --compare=$REF; rc=$?
echo "compare rc=$rc"
exit $rc
