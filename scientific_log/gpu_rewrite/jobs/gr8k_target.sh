#!/bin/bash
# gpu_rewrite GR-8k (GR8K_PREREG.md): the families' parameters from the triangle rule, by one targeted scan.
#   G8k-a  L = 11: production's triangle_closure.py --as-unknown=20 on a fresh stopped run, and the scan in mode
#          `unknowns` with those 20 as the sample
#   G8k-b  L = 11: the same export with the 20 moved to unknown.bin, adapted; the scan in mode `family` (x0 = their run
#          values, n = 1)
#   G8k-c  L = 13, under the chain lock: the families from the run's current checkpoint, the pre-registered sample, the
#          scan in mode `family` over $D/run; $D/plrun's and $D/run's listings before / after
# Steps go to $O/steps.jsonl; harness/gr8k_check.py judges. Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=768G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr8k_target
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR8K_OUT:-$S/gr8k}
D=${GR8K_D:-/data/dust/user/gdian/l13_gr8c}
B=${GR8K_BUILD:-$D/build_gr8i}
PROCS=${GR8K_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr8k | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR8K_PREREG.md
rm -rf $O; mkdir -p $O/L11
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }

# ---- the chain lock (GR-8c Amendment 4 item 3, as GR-8j): never stolen, released only if ours
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"
    exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
grep -qx adaptS $D/stages.done || { echo "## REFUSED: $D/run is not adapted"; exit 3; }

echo "## G8k-a / G8k-b: L = 11 $(date -Is)"
X=$O/L11
$PY $H/gr3b_prep.py nzprev 11 $X/nzprev.bin > /dev/null
env PL_NZPREV=$X/nzprev.bin $B/plrun $S/g3/L11 11 $X/plrun --stop-after=S > $X/plrun.log 2>&1; st L11_stop $? $X/plrun.log
$PYN $H/gr8b_adapt.py run $X/plrun/export/S $X/run --input=auto --procs=$PROCS > $X/adapt.log 2>&1; st L11_adapt $? $X/adapt.log
$PYN scripts/triangle_closure.py 11 --run=$X/run --free-from=$X/run --as-unknown=20 --procs=$PROCS --out=$X/prod.json \
    > $X/prod.log 2>&1; st L11_prod $? $X/prod.log
$PYN $H/gr8k_target.py prodsample --prod=$X/prod.json --out=$X/sample.json > $X/prodsample.log 2>&1; st L11_prodsample $? $X/prodsample.log
$PYN $H/gr8k_target.py scan 11 --run=$X/run --sample=$X/sample.json --mode=unknowns --procs=$PROCS --out=$X/a.json \
    > $X/a.log 2>&1; st L11_a $? $X/a.log
$PYN $H/gr8k_target.py ctlexport --export=$X/plrun/export/S --run=$X/run --sample=$X/sample.json --out=$X/export_ctl \
    > $X/ctlexport.log 2>&1; st L11_ctlexport $? $X/ctlexport.log
$PYN $H/gr8b_adapt.py run $X/export_ctl $X/run_ctl --input=auto --procs=$PROCS > $X/adapt_ctl.log 2>&1; st L11_adapt_ctl $? $X/adapt_ctl.log
$PYN $H/gr8k_target.py ctlfamily --sample=$X/sample.json --out=$X/family_ctl > $X/ctlfamily.log 2>&1; st L11_ctlfamily $? $X/ctlfamily.log
$PYN $H/gr8k_target.py scan 11 --run=$X/run_ctl --sample=$X/sample.json --mode=family --family=$X/family_ctl.npz \
    --procs=$PROCS --out=$X/b.json > $X/b.log 2>&1; st L11_b $? $X/b.log

echo "## G8k-c: L = 13 $(date -Is)"
listing $D/plrun > $O/plrun_listing_before.txt; listing $D/run > $O/run_listing_before.txt
/usr/bin/time -v $PYN $H/gr8k_target.py family --plrun=$D/plrun --run=$D/run --out=$O/family > $O/family.log 2>&1
st L13_family $? $O/family.log
$PYN $H/gr8k_target.py sample --family=$O/family.npz --run=$D/run --out=$O/sample.json > $O/sample.log 2>&1
st L13_sample $? $O/sample.log
/usr/bin/time -v $PYN $H/gr8k_target.py scan 13 --run=$D/run --sample=$O/sample.json --mode=family --family=$O/family.npz \
    --procs=$PROCS --out=$O/L13.json > $O/L13.log 2>&1
st L13_scan $? $O/L13.log
listing $D/plrun > $O/plrun_listing_after.txt; listing $D/run > $O/run_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr8k_check.py judge --dir=$O --out=$O/verdict.json
rm -rf $X/plrun/ckpt/*.seg
echo "## done $(date -Is)"
