#!/bin/bash
# gpu_rewrite GR-10b (GR10B_PREREG.md + Amendment 1): the second relation's support, and the large family's own test.
#   G10b-a  the controls at L = 9 and 10, re-run
#   (a)     GR-10's L = 13 small-family run with --dag=1 (directions, the dependency record, the closures)
#   (b)     the same harness seeded on the first 64 large-family members in digest order (GR-8k's family.npz)
# Read-only on the run, under the chain lock. Steps go to $O/steps.jsonl; harness/gr10b_check.py judges.
# Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr10b
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR10B_OUT:-$S/gr10b}
D=${GR10B_D:-/data/dust/user/gdian/l13_gr8c}
FAM=$S/gr9/e/family.bin
NPZ=$S/gr8k/family.npz
FSHA=$(awk '$2 == "e/family.bin" {print $1}' $R/scientific_log/gpu_rewrite/evidence/gr9/tables.sha256)
G8J=$R/scientific_log/gpu_rewrite/evidence/gr8j/L13.json
G10=$R/scientific_log/gpu_rewrite/evidence/gr10
PROCS=${GR10B_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr10b | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | $(nproc) CPUs | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR10B_PREREG.md $FAM $NPZ $G8J $G10/l13.json.gz
rm -rf $O; mkdir -p $O
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }
$PY $H/gr10_alloc_test.py > $O/alloc_test.log 2>&1; rc=$?; st alloc_test $rc $O/alloc_test.log
[ $rc -eq 0 ] || { echo "## REFUSED: the allocation test failed"; exit 3; }
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
listing $D/plrun > $O/plrun_listing_before.txt

echo "## G10b-a $(date -Is)"
for L in 9 10; do
    $PYN $H/gr10_cusp14.py control $L --seeds=20 --rounds=2 --procs=$PROCS --out=$O/c$L > $O/c$L.log 2>&1; st control$L $? $O/c$L.log
done
echo "## (a) the small family with the dependency record $(date -Is)"
/usr/bin/time -v $PYN $H/gr10_cusp14.py l13 --D=$D --family=$FAM --family-sha=$FSHA --gr8j=$G8J --rounds=3 \
    --max-keys=200000000 --wall=72000 --procs=$PROCS --dag=1 --out=$O/l13a > $O/l13a.log 2>&1
st l13a $? $O/l13a.log
echo "## (b) the large family's own test $(date -Is)"
/usr/bin/time -v $PYN $H/gr10_cusp14.py l13 --D=$D --family=$FAM --family-sha=$FSHA --gr8j=$G8J --rounds=3 \
    --max-keys=200000000 --wall=72000 --procs=$PROCS --dag=1 --seeds-npz=$NPZ --seeds-fam=0 --seeds-n=64 \
    --label="L13 large-family seeds" --out=$O/l13b > $O/l13b.log 2>&1
st l13b $? $O/l13b.log
listing $D/plrun > $O/plrun_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr10b_check.py judge --dir=$O --gr10=$G10 --out=$O/verdict.json
echo "## done $(date -Is)"
