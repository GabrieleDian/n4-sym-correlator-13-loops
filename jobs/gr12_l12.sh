#!/bin/bash
# gpu_rewrite GR-12, the L = 12 scale test (GR12_PREREG.md section 4.2, check D): the published file's nonzero
# f-graphs written by the writer from the published rows (their own labelling and edges), verified against the
# published file (A, A', B); the rate. harness/gr12_check.py l12 decides.
# Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=06:00:00
#SBATCH --job-name=gr12_l12
#SBATCH --output=logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source jobs/gr12_common.sh
O=${GR12_OUT:-$S/gr12/l12}
header "gr12 l12"
mkdir -p $O/L12          # not removed: the map and reduce units resume
touch $O/steps.jsonl
F=$O/L12/f_graph_12.parquet
rm -f $F $F.unverified $O/L12.vB.json $O/verdict.json      # (a rerun never inherits the previous verdict)
echo "## export $(date -Is)"
run L12.export $O/L12.export.log $X export --L=12 --source=pub:12 --work=$O/work/L12 --out=$F --procs=$PROCS \
    --report=$O/L12.export.json --label="L = 12 scale test: the published nonzero vector, re-encoded" \
    || { echo "## export FAILED"; exit 1; }
echo "## verify $(date -Is)"
rm -rf $O/work/L12.vB
run L12.vB $O/L12.vB.log $X verify --file=$F --L=12 --truth=pub:12 --published-B --work=$O/work/L12.vB \
    --out=$O/L12.vB.json --procs=$PROCS || { echo "## verify FAILED: the file kept as $F.unverified"; mv $F $F.unverified; exit 1; }
echo "## judge $(date -Is)"
$PY $H/gr12_check.py l12 --dir=$O --out=$O/verdict.json; rc=$?
rm -rf $O/work/L12.vB
echo "## done $(date -Is): judge exit $rc"
exit $rc
