#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=c4_values
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclude=max-wn110
# pipeline_completion C-4 -- the VALUE comparison of the completed emits of job <c4 job> against the
# published loop-L data (scripts/emit_vs_published.py), from a FROZEN worktree, judged against
# scientific_log/pipeline_completion/expected_C4_values.json (read from the worktree, sha printed).
# Each completed emit is verified against the sha256 the stage recorded before it is read.
#   sbatch --mincpus=112 Maxwell/c4_values.sh <frozen worktree> <c4 job id> [<L> ...]
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
WT=$1; CJ=$2; shift 2
[ -d "$WT" ] && [ -n "$CJ" ] || { echo "usage: $0 <frozen worktree> <c4 job id> [<L> ...]"; exit 2; }
LOOPS=${*:-8 9 10 11 12}
MAIN=/data/dust/user/gdian/bootstrap-rules
SCRATCH=/data/dust/user/gdian/scratch_t2
EVID=$MAIN/scientific_log/pipeline_completion/evidence/c4
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0
cd "$WT" || exit 1
[ -e data ] || ln -s $MAIN/data data
EXPREL=scientific_log/pipeline_completion/expected_C4_values.json
git diff --quiet HEAD -- scripts src Maxwell $EXPREL \
  && [ -z "$(git status --porcelain --untracked-files=all -- scripts src Maxwell $EXPREL)" ] \
  || { echo "REFUSE: worktree dirty"; exit 3; }
CMT=$(git rev-parse --short HEAD); EXP=$WT/$EXPREL
TAG="c4v_${SLURM_JOB_ID:-login}"
cp "$EXP" "$EVID/expected_C4_values_frozen_${TAG}.json"
PROCS=$(( ${SLURM_CPUS_ON_NODE:-16} * 7 / 8 ))
echo "=== node ${SLURM_JOB_NODELIST:-$(hostname -s)}, procs $PROCS; worktree @ $CMT; completed emits of job $CJ; loops $LOOPS"
echo "=== expectation $EXP sha256 $(sha256sum "$EXP" | cut -c1-64)"; date
OK=1
for L in $LOOPS; do
  EMIT=$SCRATCH/emit_L${L}_c4_${CJ}.tsv
  REC=$(python -c "import json; print(json.load(open('$EVID/L${L}_c4_${CJ}.json'))['emit_completed']['sha256'])") \
    || { echo "L = $L: no recorded completed emit"; OK=0; continue; }
  [ "$(sha256sum "$EMIT" | cut -c1-64)" = "$REC" ] || { echo "L = $L: $EMIT does not hash to the recorded $REC"; OK=0; continue; }
  echo "=== L = $L: $EMIT (sha256 ${REC:0:16} = the stage's record)"; date
  python scripts/emit_vs_published.py --loop=$L --emit="$EMIT" --procs=$PROCS \
      --out="$EVID/values_L${L}_${TAG}.json" > "$EVID/values_L${L}_${TAG}.log" 2>&1
  tail -3 "$EVID/values_L${L}_${TAG}.log"
  python - "$EXP" "$L" "$EVID/values_L${L}_${TAG}.json" <<'PY' || OK=0
import json, sys
exp, L, res = json.load(open(sys.argv[1]))["expected"][sys.argv[2]], sys.argv[2], json.load(open(sys.argv[3]))
ok = all(res[k] == exp[k] for k in ("published_nonzero", "equal", "differ", "missing", "extra_nonzero"))
if "differ_list" in exp:
    got = {x[0]: {"row": x[1], "num": x[2], "published": x[3], "emit": x[4]} for x in res["differ_list"]}
    ok &= got == exp["differ_list"]
print(f"  L = {L}: {'AS PRE-REGISTERED' if ok else 'DIFFERS FROM THE PRE-REGISTRATION -- STOP AND REPORT'} "
      f"(equal {res['equal']:,}, differ {res['differ']}, missing {res['missing']}, extra {res['extra_nonzero']})")
sys.exit(0 if ok else 1)
PY
done
echo "C-4 VALUES $([ $OK = 1 ] && echo PASS || echo FAIL) (job ${SLURM_JOB_ID:-login}, worktree $CMT, emits of job $CJ)"; date
[ $OK = 1 ] || exit 1
