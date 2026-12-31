#!/bin/bash
# The coefficient A_9 of the eighteen-point anti-prism (paper, section 8) from the local 14 -> 13 cusp equations.
#   controls   A_6, A_7, A_8 from the published loop-(L-1) data, every member against its published coefficient, and a
#              mutant each; the eighteen-point run starts only if all pass
#   l14        eighteen points on the completed 13-loop vector, read-only under the chain lock
#   inputs     the first step with every 13-loop coefficient unknown: the rung rule's uses, and the five inputs of A_9
#   check      the results against the numbers of the paper
# Submit from the root of a checkout that does not change while the job runs (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --job-name=ap_local
#SBATCH --output=logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/harness
S=${N4_WORK:-$PWD/work}
O=${AP_OUT:-$S/ap_local}
D=${N4_L13_RUN:-$S/l13}
REL=${AP_RELEASE:-$R/data/release}
DTL=$R/reference/gr11/l13/dtless_final.json
PROCS=${AP_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# ap_local | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | $(nproc) CPUs | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum $DTL $REL/SHA256SUMS
if [ -e $O ]; then echo "## REFUSED: $O exists"; exit 3; fi
mkdir -p $O
st() { printf '{"step": "%s", "exit": %s}\n' "$1" $2 >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }

fail=0
for M in 6 7 8; do
    $PYN $H/ap_local.py control $M --procs=$PROCS --mutate=auto --members=1 --out=$O/c$M > $O/c$M.log 2>&1
    rc=$?; st control$M $rc; grep -E "CONTROL|MUTANT|members" $O/c$M.log
    [ $rc -eq 0 ] || fail=1
done
[ $fail -eq 0 ] || { echo "## REFUSED: a control failed; the eighteen-point run is not started"; exit 3; }

if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
{ listing $D/plrun; listing $D/run; } > $O/listing_before.txt

$PYN $H/ap_local.py l13 --D=$D --release=$REL --dtless=$DTL --procs=$PROCS --members=1 --out=$O/l14 > $O/l14.log 2>&1
rc=$?; st l14 $rc; [ $rc -eq 0 ] || fail=1
grep -E "bindings:|A_9|members:|efusal" $O/l14.log | cut -c1-600
$PYN $H/ap_inputs.py --D=$D --dtless=$DTL --procs=$PROCS --out=$O/inputs.json > $O/inputs.log 2>&1
rc=$?; st inputs $rc; [ $rc -eq 0 ] || fail=1
cat $O/inputs.log
$PYN $H/ap_check.py $O/l14.json $O/inputs.json | tee $O/check.log; rc=${PIPESTATUS[0]}; st check $rc; [ $rc -eq 0 ] || fail=1

{ listing $D/plrun; listing $D/run; } > $O/listing_after.txt
cmp -s $O/listing_before.txt $O/listing_after.txt || { echo "## WARNING: the run directory's listing changed"; fail=1; }
echo "## $([ $fail -eq 0 ] && echo PASS || echo FAIL) | $(date -Is)"
exit $fail
