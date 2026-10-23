#!/bin/bash
# n4 dataset: canonical exports of the published loops 1..11 (nonzero), each verified against the published file;
# and the existing loop-12 export re-verified with the current verifier. From the frozen worktree $D/wt.
D=/data/dust/user/gdian/gpu_scratch/n4ds
PY=/data/dust/user/gdian/conda/envs/gpu-feasibility/bin/python
X=$D/wt/scientific_log/gpu_rewrite/harness/gr12_export.py
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0
for L in 1 2 3 4 5 6 7 8 9 10 11; do
  mkdir -p $D/L$L
  $PY $X export --source=pub:$L --L=$L --work=$D/L$L/work --out=$D/L$L/f_graph_$L.parquet --procs=16 \
      --label="n4 dataset: published loop $L, canonical" > $D/L$L/export.log 2>&1
  echo "L$L export rc=$?"
  $PY $X verify --file=$D/L$L/f_graph_$L.parquet --L=$L --truth=pub:$L --published-B --work=$D/L$L/vwork \
      --out=$D/L$L/verify.json --procs=16 > $D/L$L/verify.log 2>&1
  echo "L$L verify rc=$?"
done
mkdir -p $D/L12
$PY $X verify --file=/data/dust/user/gdian/gpu_scratch/gr12/l12/L12/f_graph_12.parquet --L=12 --truth=pub:12 \
    --published-B --work=$D/L12/vwork --out=$D/L12/verify.json --procs=32 > $D/L12/verify.log 2>&1
echo "L12 verify rc=$?"
echo ALLDONE
