#!/bin/bash
# n4 dataset: flatten every loop into the release format and check each file against its source.
#   L = 1      the published file itself (K5, non-planar: no canonical clockwise embedding; the authors' row)
#   L = 2..11  the canonical exports of the published files ($D/L<L>, each verified A/A'/B against the published)
#   L = 12     the canonical export (gr12/l12, verified) with the one correction: 1a4288ab..., 57/8 -> 25/8
#   L = 13     f_graph_13.parquet (GR-12)
D=/data/dust/user/gdian/gpu_scratch/n4ds
PY=/data/dust/user/gdian/conda/envs/gpu-feasibility/bin/python
F=$D/wt2/scientific_log/dataset_release/flatten.py
OUT=$D/release/f_graphs
mkdir -p $OUT
ROW6='bcde,aelp,apkd,acmo,aonb,ghmj,fjni,fiom,gnoh,fklg,cpjm,bnjp,dkfh,eigl,dhie,blkc|=25/8'
src() {
  case $1 in
    1) echo /data/dust/user/gdian/bootstrap-rules/data/f_graphs/f_graph_1.parquet ;;
    12) echo /data/dust/user/gdian/gpu_scratch/gr12/l12/L12/f_graph_12.parquet ;;
    13) echo /data/dust/user/gdian/gpu_scratch/gr12/l13/L13/f_graph_13.parquet ;;
    *) echo $D/L$1/f_graph_$1.parquet ;;
  esac
}
for L in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
  S=$(src $L)
  if [ $L = 12 ]; then OV="--override=$ROW6"; else OV=""; fi
  $PY $F flatten --src=$S --L=$L --out=$OUT/f_graph_$L.parquet $OV --label="n4-sym-correlator-13-loops, loop $L" \
      > $D/release/flatten_$L.log 2>&1
  echo "L$L flatten rc=$?"
  $PY $F check --src=$S --out=$OUT/f_graph_$L.parquet $OV > $D/release/check_$L.log 2>&1
  echo "L$L check rc=$? $(cat $D/release/check_$L.log)"
done
echo ALLDONE
