#!/bin/bash
# gpu_rewrite GR-8j (GR8J_PREREG.md): the L = 13 DT-less graphs and their triangle equations.
#   G8j-a  at L = 11: a fresh plrun stopped after S, adapted; production's triangle_closure.py --free-from on it, and
#          harness/gr8j_dtless.py with --worker=read (production's _scan_L) and --worker=mmap
#   L = 13 (after link B's adaptS wrote $D/run; GR-8c Amendment 4): under the chain lock, the small family's digests,
#          then gr8j_dtless.py run 13 on $D/run (read-only); $D/plrun's and $D/run's listings before / after
# Steps go to $O/steps.jsonl; harness/gr8j_check.py judges. Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=768G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr8j_dtless
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR8J_OUT:-$S/gr8j}
D=${GR8J_D:-/data/dust/user/gdian/l13_gr8c}
B=${GR8J_BUILD:-$D/build_gr8i}
PROCS=${GR8J_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr8j | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR8J_PREREG.md
rm -rf $O; mkdir -p $O/L11
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }

# ---- the chain lock for the L = 13 part (GR-8c Amendment 4 item 3): never stolen, released only if ours
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null) (sacct: $(sacct -j $(cat $D/chain.lock/job 2>/dev/null) -n -X -o State 2>/dev/null | head -1 | tr -d ' '))"
    exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
grep -qx adaptS $D/stages.done || { echo "## REFUSED: $D/run is not adapted (adaptS not in $D/stages.done)"; exit 3; }

echo "## G8j-a: L = 11 $(date -Is)"
$PY $H/gr3b_prep.py nzprev 11 $O/L11/nzprev.bin > /dev/null
env PL_NZPREV=$O/L11/nzprev.bin $B/plrun $S/g3/L11 11 $O/L11/plrun --stop-after=S > $O/L11/plrun.log 2>&1
st L11_stop $? $O/L11/plrun.log
$PYN $H/gr8b_adapt.py run $O/L11/plrun/export/S $O/L11/run --input=auto --procs=$PROCS > $O/L11/adapt.log 2>&1
st L11_adapt $? $O/L11/adapt.log
$PYN scripts/triangle_closure.py 11 --run=$O/L11/run --free-from=$O/L11/run --procs=$PROCS --out=$O/L11/prod.json > $O/L11/prod.log 2>&1
st L11_prod $? $O/L11/prod.log
for w in read mmap; do
    $PYN $H/gr8j_dtless.py run 11 --run=$O/L11/run --worker=$w --procs=$PROCS --out=$O/L11/$w.json > $O/L11/$w.log 2>&1
    st L11_$w $? $O/L11/$w.log
done

echo "## L = 13 $(date -Is)"
listing $D/plrun > $O/plrun_listing_before.txt; listing $D/run > $O/run_listing_before.txt
$PYN $H/gr8j_dtless.py small --rows=$S/l13_elim_probe/rows.npz --plrun=$D/plrun --out=$O/small_family.tsv > $O/small.log 2>&1
st L13_small $? $O/small.log
/usr/bin/time -v $PYN $H/gr8j_dtless.py run 13 --run=$D/run --small=$O/small_family.tsv --worker=mmap --procs=$PROCS \
    --out=$O/L13.json > $O/L13.log 2>&1
st L13 $? $O/L13.log
listing $D/plrun > $O/plrun_listing_after.txt; listing $D/run > $O/run_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr8j_check.py judge --dir=$O --out=$O/verdict.json
rm -rf $O/L11/plrun/ckpt/*.seg
echo "## done $(date -Is)"
