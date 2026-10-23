#!/bin/bash
# gpu_rewrite GR-10b, Amendment 2: (b) re-run with rounds <= 2 (the large family's own test; its round-2 result known
# from the first job 25335891 -- a reproduction and a clean stop), then the judge on a directory holding the first
# job's controls and (a) (copied, sha256 listed) and this job's (b). Read-only on the run, under the chain lock.
# Submit FROM A FROZEN WORKTREE's root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=0-08:00:00
#SBATCH --job-name=gr10b_b
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/scientific_log/gpu_rewrite/harness
S=/data/dust/user/gdian/gpu_scratch
O1=${GR10B_FIRST:-$S/gr10b}
O=${GR10B_OUT:-$S/gr10b_b}
D=${GR10B_D:-/data/dust/user/gdian/l13_gr8c}
FAM=$S/gr9/e/family.bin
NPZ=$S/gr8k/family.npz
FSHA=$(awk '$2 == "e/family.bin" {print $1}' $R/scientific_log/gpu_rewrite/evidence/gr9/tables.sha256)
G8J=$R/scientific_log/gpu_rewrite/evidence/gr8j/L13.json
G10=$R/scientific_log/gpu_rewrite/evidence/gr10
PROCS=${GR10B_PROCS:-$(nproc)}
ME=${SLURM_JOB_ID:-pid$$}
echo "# gr10b_b | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | $(nproc) CPUs | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum scientific_log/gpu_rewrite/GR10B_PREREG.md $FAM $NPZ $G8J $G10/l13.json.gz
rm -rf $O; mkdir -p $O
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" $2 "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
listing() { (cd $1 && find . -type f -printf '%P %s %T@\n' | sort); }
# the first job's controls and (a)
for f in c9.json c10.json c9.log c10.log l13a.json l13a.log alloc_test.log; do cp $O1/$f $O/$f; done
(cd $O && sha256sum c9.json c10.json l13a.json) | tee $O/first_job_files.sha256
grep -E '"(alloc_test|control9|control10|l13a)"' $O1/steps.jsonl >> $O/steps.jsonl
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
trap release EXIT
listing $D/plrun > $O/plrun_listing_before.txt
echo "## (b) the large family's own test, rounds <= 2 $(date -Is)"
/usr/bin/time -v $PYN $H/gr10_cusp14.py l13 --D=$D --family=$FAM --family-sha=$FSHA --gr8j=$G8J --rounds=2 \
    --max-keys=200000000 --wall=72000 --procs=$PROCS --dag=1 --seeds-npz=$NPZ --seeds-fam=0 --seeds-n=64 \
    --label="L13 large-family seeds" --out=$O/l13b > $O/l13b.log 2>&1
st l13b $? $O/l13b.log
listing $D/plrun > $O/plrun_listing_after.txt
echo "## judge $(date -Is)"
$PY $H/gr10b_check.py judge --dir=$O --gr10=$G10 --out=$O/verdict.json
echo "## done $(date -Is)"
