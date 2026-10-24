#!/bin/bash
# n4 dataset: canonical exports of the published loops 2..11 (nonzero), each verified against the published file;
# and loop 12's export (jobs/gr12_l12.sh, run first) re-verified. Run from the repository root (docs/REPRODUCE.md, step 7), with
# the native environment (environment-native.yml: pyarrow 25.0.0) active or N4_PYTHON set. Exit 1 at the first failure.
set -o pipefail
R=$(pwd)
D=${N4_WORK:-$R/work}/n4ds
PY=${N4_PYTHON:-python}
X=$R/harness/gr12_export.py
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0
for L in 2 3 4 5 6 7 8 9 10 11; do         # (loop 1, K5, has no planar embedding: the release keeps the published row)
  mkdir -p $D/L$L
  $PY $X export --source=pub:$L --L=$L --work=$D/L$L/work --out=$D/L$L/f_graph_$L.parquet --procs=16 \
      --label="n4 dataset: published loop $L, canonical" > $D/L$L/export.log 2>&1 || { echo "L$L export FAILED: $D/L$L/export.log"; exit 1; }
  $PY $X verify --file=$D/L$L/f_graph_$L.parquet --L=$L --truth=pub:$L --published-B --work=$D/L$L/vwork \
      --out=$D/L$L/verify.json --procs=16 > $D/L$L/verify.log 2>&1 || { echo "L$L verify FAILED: $D/L$L/verify.log"; exit 1; }
  echo "L$L exported and verified"
done
mkdir -p $D/L12
$PY $X verify --file=${N4_WORK:-$R/work}/gr12/l12/L12/f_graph_12.parquet --L=12 --truth=pub:12 \
    --published-B --work=$D/L12/vwork --out=$D/L12/verify.json --procs=32 > $D/L12/verify.log 2>&1 \
    || { echo "L12 verify FAILED: $D/L12/verify.log"; exit 1; }
echo "L12 verified; ALL DONE"
