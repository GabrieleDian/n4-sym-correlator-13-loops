#!/bin/bash
# n4 dataset: flatten every loop into the release format and check each file against its source. Run from the
# repository root (docs/REPRODUCE.md, step 7), with the native environment (environment-native.yml: pyarrow 25.0.0)
# active or N4_PYTHON set, after release/export_1_11.sh, jobs/gr12_l12.sh and jobs/gr12_l13.sh.
#   L = 1      the published file itself (K5, non-planar: no canonical clockwise embedding; the authors' row)
#   L = 2..11  the canonical exports of the published files ($D/L<L>, each verified A/A'/B against the published)
#   L = 12     the canonical export (jobs/gr12_l12.sh, verified) with the one correction: 1a4288ab..., 57/8 -> 25/8
#   L = 13     f_graph_13.parquet (jobs/gr12_l13.sh)
# Writes $D/release/f_graphs/ (refused if a file exists). Exit 1 at the first failure.
set -o pipefail
R=$(pwd)
W=${N4_WORK:-$R/work}
D=$W/n4ds
PY=${N4_PYTHON:-python}
F=$R/release/flatten.py
OUT=$D/release/f_graphs
mkdir -p $OUT
ROW6='bcde,aelp,apkd,acmo,aonb,ghmj,fjni,fiom,gnoh,fklg,cpjm,bnjp,dkfh,eigl,dhie,blkc|=25/8'
src() {
  case $1 in
    1) echo $R/data/f_graphs/f_graph_1.parquet ;;
    12) echo $W/gr12/l12/L12/f_graph_12.parquet ;;
    13) echo $W/gr12/l13/L13/f_graph_13.parquet ;;
    *) echo $D/L$1/f_graph_$1.parquet ;;
  esac
}
# each source must have passed its verification against the published data (loops 2-12) or the run (loop 13), and be
# the file that verification read: its sha256 is the one the verification recorded
verified() {
  case $1 in
    1) return 0 ;;                                       # the published file itself
    13) v=$W/gr12/l13/L13.vA.json; j=$W/gr12/l13/verdict.json ;;   # jobs/gr12_l13.sh's verification and judge
    *) v=$D/L$1/verify.json; j=$v ;;                     # release/export_1_11.sh
  esac
  $PY - "$2" "$v" "$j" <<'PY' 2>/dev/null
import hashlib, json, sys
src, v, j = sys.argv[1:]
h = hashlib.sha256()
with open(src, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
rec, verdict = json.load(open(v)), json.load(open(j))
sys.exit(0 if rec["verdict"] == verdict["verdict"] == "PASS" and rec["file_sha256"] == h.hexdigest() else 1)
PY
}
for L in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
  S=$(src $L)
  verified $L $S || { echo "L$L: no passing verification of this $S (by its sha256); refuse"; exit 1; }
  if [ $L = 12 ]; then OV="--override=$ROW6"; else OV=""; fi
  $PY $F flatten --src=$S --L=$L --out=$OUT/f_graph_$L.parquet $OV --label="n4-sym-correlator-13-loops, loop $L" \
      > $D/release/flatten_$L.log 2>&1 || { echo "L$L flatten FAILED: $D/release/flatten_$L.log"; exit 1; }
  $PY $F check --src=$S --out=$OUT/f_graph_$L.parquet $OV > $D/release/check_$L.log 2>&1 \
      || { echo "L$L check FAILED: $D/release/check_$L.log"; exit 1; }
  echo "L$L flattened and checked: $(cat $D/release/check_$L.log)"
done
echo "ALL DONE: $OUT"
