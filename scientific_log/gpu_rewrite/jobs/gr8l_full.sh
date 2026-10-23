#!/bin/bash
# gpu_rewrite GR-8l (GR8L_PREREG.md + Amendment 1): the triangle rule on every site of the free families.
#   G8l-a  L = 11: a fresh stopped run; production's --as-unknown=20 picks; the ten partners (ctlpairs); the 30 moved to
#          undetermined; gr8k_target.py scan and gr8l_full.py run on the same control, per site
#   G8l-b  L = 13, under the chain lock: gr8l_full.py run over $D/run with GR-8k's family file; GR-8k's sites compared
# Steps go to $O/steps.jsonl; harness/gr8l_check.py judges. Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=768G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gr8l_full
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O=${GR8L_OUT:-$S/gr8l}
D=${GR8L_D:-/data/dust/user/gdian/l13_gr8c}
B=${GR8L_BUILD:-}                      # (Amendment 3: empty -> plrun built on this node into $O/build)
FAM=${GR8L_FAMILY:-$S/gr8k/family.npz}
PROCS=${GR8L_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr8l | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR8L_PREREG.md $FAM
rm -rf $O; mkdir -p $O/L11
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
grep -qx adaptS $D/stages.done || { echo "## REFUSED: $D/run is not adapted"; exit 3; }

if [ -z "$B" ]; then
    B=$O/build
    GR8E_TARGETS=plrun bash scientific_log/gpu_rewrite/jobs/gr8e_build.sh B0 $B > $O/build.log 2>&1; st build $? $O/build.log
fi
echo "## G8l-a: L = 11 $(date -Is)"
X=$O/L11
$PY $H/gr3b_prep.py nzprev 11 $X/nzprev.bin > /dev/null
env PL_NZPREV=$X/nzprev.bin $B/plrun $S/g3/L11 11 $X/plrun --stop-after=S > $X/plrun.log 2>&1; st L11_stop $? $X/plrun.log
$PYN $H/gr8b_adapt.py run $X/plrun/export/S $X/run --input=auto --procs=$PROCS > $X/adapt.log 2>&1; st L11_adapt $? $X/adapt.log
$PYN scripts/triangle_closure.py 11 --run=$X/run --free-from=$X/run --as-unknown=20 --procs=$PROCS --out=$X/prod.json \
    > $X/prod.log 2>&1; st L11_prod $? $X/prod.log
$PYN $H/gr8k_target.py prodsample --prod=$X/prod.json --out=$X/sample20.json > $X/prodsample.log 2>&1; st L11_prodsample $? $X/prodsample.log
$PYN $H/gr8k_target.py scan 11 --run=$X/run --sample=$X/sample20.json --mode=unknowns --procs=$PROCS --out=$X/a.json \
    > $X/a.log 2>&1; st L11_a $? $X/a.log
$PYN $H/gr8l_full.py ctlpairs --a=$X/a.json --sample=$X/sample20.json --run=$X/run --out=$X/pairs > $X/pairs.log 2>&1
st L11_pairs $? $X/pairs.log
$PYN $H/gr8k_target.py ctlexport --export=$X/plrun/export/S --run=$X/run --sample=$X/pairs_sample.json --out=$X/export_ctl \
    > $X/ctlexport.log 2>&1; st L11_ctlexport $? $X/ctlexport.log
$PYN $H/gr8b_adapt.py run $X/export_ctl $X/run_ctl --input=auto --procs=$PROCS > $X/adapt_ctl.log 2>&1; st L11_adapt_ctl $? $X/adapt_ctl.log
$PYN $H/gr8k_target.py scan 11 --run=$X/run_ctl --sample=$X/pairs_sample.json --mode=family --family=$X/pairs.npz \
    --procs=$PROCS --out=$X/b.json > $X/b.log 2>&1; st L11_gr8k $? $X/b.log
$PYN $H/gr8l_full.py run 11 --run=$X/run_ctl --family=$X/pairs.npz --procs=$PROCS --out=$X/l.json > $X/l.log 2>&1
st L11_gr8l $? $X/l.log

echo "## G8l-b: L = 13 $(date -Is)"
listing $D/plrun > $O/plrun_listing_before.txt; listing $D/run > $O/run_listing_before.txt
/usr/bin/time -v $PYN $H/gr8l_full.py run 13 --run=$D/run --family=$FAM --gr8k=$R/scientific_log/gpu_rewrite/evidence/gr8k/L13.json.gz \
    --table=$O/L13_sites.tsv.gz --procs=$PROCS --out=$O/L13.json > $O/L13.log 2>&1
st L13 $? $O/L13.log
listing $D/plrun > $O/plrun_listing_after.txt; listing $D/run > $O/run_listing_after.txt

echo "## judge $(date -Is)"
$PY $H/gr8l_check.py judge --dir=$O --family=$FAM --out=$O/verdict.json
rm -rf $X/plrun/ckpt/*.seg
echo "## done $(date -Is)"
