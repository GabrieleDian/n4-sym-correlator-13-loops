#!/bin/bash
# gpu_rewrite GR-10 (GR10_PREREG.md + Amendment 1): the 14 -> 13 cusp equations around the small family.
#   G10-a   the hidden-value control at L = 9 and 10 (20 seeds each, rounds <= 2)
#   G10-a'  the mutant at L = 9 (the first determined seed's target value + 1)
#   G10-b/c L = 13, read-only under the chain lock: the bindings, then the rounds around the 64 members
# Steps go to $O/steps.jsonl; harness/gr10_check.py judges. Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr10_cusp14
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR10_OUT:-$S/gr10}
D=${GR10_D:-/data/dust/user/gdian/l13_gr8c}
FAM=${GR10_FAMILY:-$S/gr9/e/family.bin}
FSHA=$(awk '$2 == "e/family.bin" {print $1}' $R/scientific_log/gpu_rewrite/evidence/gr9/tables.sha256)
G8J=$R/scientific_log/gpu_rewrite/evidence/gr8j/L13.json
PROCS=${GR10_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr10 | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | $(nproc) CPUs | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR10_PREREG.md $FAM $G8J; echo "family.bin expected $FSHA"
rm -rf $O; mkdir -p $O
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
listing $D/plrun > $O/plrun_listing_before.txt

echo "## the allocation test (Amendment 3) $(date -Is)"
$PY $H/gr10_alloc_test.py > $O/alloc_test.log 2>&1; rc=$?; st alloc_test $rc $O/alloc_test.log; cat $O/alloc_test.log
[ $rc -eq 0 ] || { echo "## REFUSED: the allocation test failed"; exit 3; }

echo "## G10-a $(date -Is)"
for L in 9 10; do
    $PYN $H/gr10_cusp14.py control $L --seeds=20 --rounds=2 --procs=$PROCS --out=$O/c$L > $O/c$L.log 2>&1; st control$L $? $O/c$L.log
done
echo "## G10-a' $(date -Is)"
TGT=$($PY -c "import json; j=json.load(open('$O/c9.json')); print(next(x['mutant_target'] for x in j['items'] if x['s_S']['determined']))" 2>/dev/null)
echo "  mutant target: $TGT"
$PYN $H/gr10_cusp14.py control 9 --seeds=20 --rounds=2 --procs=$PROCS --mutate=${TGT:-none} --out=$O/c9m > $O/c9m.log 2>&1
st mutant9 $? $O/c9m.log

echo "## G10-b, G10-c at L = 13 $(date -Is)"
/usr/bin/time -v $PYN $H/gr10_cusp14.py l13 --D=$D --family=$FAM --family-sha=$FSHA --gr8j=$G8J --rounds=3 \
    --max-keys=200000000 --wall=72000 --procs=$PROCS --out=$O/l13 > $O/l13.log 2>&1
st l13 $? $O/l13.log
listing $D/plrun > $O/plrun_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr10_check.py judge --dir=$O --family-sha=$FSHA --out=$O/verdict.json
echo "## done $(date -Is)"
