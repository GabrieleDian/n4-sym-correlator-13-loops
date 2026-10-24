#!/bin/bash
# gpu_rewrite GR-12, the L = 13 export and its verification (GR12_PREREG.md section 4.3): under the chain lock of
# $D = ${N4_L13_RUN:-${N4_WORK:-$PWD/work}/l13} (refused if held; released on exit), the completed vector ($D/run plus
# $D/dtless_final.json) written as f_graph_13.parquet, then A, A' and E against emit.tsv, dtless_final.json and
# family.npz; F after the lock is released. harness/gr12_check.py l13 decides. The wall: GR12_PREREG.md Amendment 2.
# Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=12:00:00
#SBATCH --job-name=gr12_l13
#SBATCH --output=logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source jobs/gr12_common.sh
D=${N4_L13_RUN:-${N4_WORK:-$PWD/work}/l13}
O=${GR12_OUT:-$S/gr12/l13}
header "gr12 l13"
mkdir -p $O/L13          # not removed: the map and reduce units resume
touch $O/steps.jsonl
F=$O/L13/f_graph_13.parquet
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
rm -f $F $F.unverified $O/L13.vA.json $O/verdict.json      # (a rerun never inherits the previous verdict)
echo "## export $(date -Is)"
run L13.export $O/L13.export.log $X export --L=13 --source=run:$D/run,dtless:$D/dtless_final.json \
    --work=$O/work/L13 --out=$F --procs=$PROCS --report=$O/L13.export.json \
    --value-convention="the run's values; row 6 of loop 12 entered the run as 25/8 (the candidate erratum)" \
    --label="the completed L = 13 vector of GR-11: closed, CORE_CERTIFIED; coverage unmeasured; the families' values on GR-10 / GR-10b alone" \
    || { echo "## export FAILED"; exit 1; }
echo "## verify $(date -Is)"
rm -rf $O/work/L13.vA
run L13.vA $O/L13.vA.log $X verify --file=$F --L=13 --truth=run:$D/run,dtless:$D/dtless_final.json \
    --work=$O/work/L13.vA --out=$O/L13.vA.json --procs=$PROCS --family=$S/gr8k/family.npz --s=-1/2,-7/4 \
    --expect-dtless=0772ad1e:3/4,27554eb4:4,b5bb9e6f:-15/4 --expect-hist=$H/gr12_l13_tally.txt --hist-plus=3/4,4,-15/4 \
    || { echo "## verify FAILED: the file kept as $F.unverified"; mv $F $F.unverified; exit 1; }
release
trap - EXIT
echo "## F (reported) $(date -Is)"
mma $F
echo "## judge $(date -Is)"
$PY $H/gr12_check.py l13 --dir=$O --out=$O/verdict.json; rc=$?
sha256sum $F | tee $O/f_graph_13.sha256
rm -rf $O/work/L13.vA
echo "## done $(date -Is): judge exit $rc"
exit $rc
