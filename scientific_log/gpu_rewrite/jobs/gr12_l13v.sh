#!/bin/bash
# gpu_rewrite GR-12 Amendment 3: the L = 13 verification and F re-run on the file the L = 13 job wrote, unchanged
# ($S/gr12/l13/L13/f_graph_13.parquet, sha256 e102bbe5...; refused if its sha differs). Under the chain lock of
# $D = /data/dust/user/gdian/l13_gr8c (refused if held; released on exit): famcheck's self-test, then A, A' and E
# against emit.tsv, dtless_final.json and family.npz, whose hashes must equal the export's ($E/inputs.sha256); F after
# the lock is released. harness/gr12_check.py l13v decides. A refusal (exit 3, before the judge) is read from the log.
# Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=04:00:00
#SBATCH --job-name=gr12_l13v
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source scientific_log/gpu_rewrite/jobs/gr12_common.sh
D=/data/dust/user/gdian/l13_gr8c
E=$S/gr12/l13
O=${GR12_OUT:-$S/gr12/l13v}
SHA=e102bbe5898dcfba31761fff46869b3ba7cd5d1e8398fb9d14e0b384f8829b1b
header "gr12 l13v"
mkdir $O || { echo "## REFUSED: $O exists"; exit 3; }
touch $O/steps.jsonl
F=$E/L13/f_graph_13.parquet
sha256sum $F | tee $O/f_graph_13.sha256
if [ "$(cut -d' ' -f1 $O/f_graph_13.sha256)" != "$SHA" ]; then echo "## REFUSED: $F is not $SHA"; exit 3; fi
run famtest $O/famtest.log $PYN $H/gr12_famtest.py --work=$O/work/famtest || { echo "## REFUSED: the self-test"; exit 3; }
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; step lock 3 ""; exit 3
fi
echo "$ME" > $D/chain.lock/job
step lock 0 ""
release() {
    if [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ]; then rm -r $D/chain.lock && step unlock 0 ""; fi
}
trap release EXIT
sha256sum $D/run/CORE_CERTIFIED.json $D/dtless_final.json $S/gr8k/family.npz | tee $O/inputs.sha256
cmp -s $O/inputs.sha256 $E/inputs.sha256 || { echo "## REFUSED: the inputs differ from the export's"; step inputs 3 ""; exit 3; }
echo "## verify $(date -Is)"
run L13.vA $O/L13.vA.log $X verify --file=$F --L=13 --truth=run:$D/run,dtless:$D/dtless_final.json \
    --work=$O/work/L13.vA --out=$O/L13.vA.json --procs=$PROCS --family=$S/gr8k/family.npz --s=-1/2,-7/4 \
    --expect-dtless=0772ad1e:3/4,27554eb4:4,b5bb9e6f:-15/4 --expect-hist=$H/gr12_l13_tally.txt --hist-plus=3/4,4,-15/4
release
trap - EXIT
echo "## F (reported) $(date -Is)"
mma $F
echo "## judge $(date -Is)"
$PY $H/gr12_check.py l13v --dir=$O --export-dir=$E --out=$O/verdict.json
J=$?
[ $J -eq 0 ] && rm -rf $O/work     # kept on a FAIL, for the diagnosis
echo "## done $(date -Is) | judge exit $J"
exit $J
