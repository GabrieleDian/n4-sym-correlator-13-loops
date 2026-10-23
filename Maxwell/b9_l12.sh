#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=b9_l12
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=48:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclude=max-wn110
# barren_fibres B-9 WP-5 / WP-6: the certified L = 12 --presat run, ONE run directory in TWO jobs from ONE
# frozen worktree, judged in-job by evidence/b9/judge_b9_l12.py against the pre-registration
# evidence/b9_plan/wp4/expected_B9_L12.json (committed 281a95e + ERRATA.md eee9265, read FROM THE WORKTREE,
# manifest-checked, a copy kept beside the verdict). From Maxwell/f5_l12.sh: N = 32 owners, the coordinator
# alone on node 0, the shards as exact srun steps on K = 5 shard nodes, --reclaim, the injection verified
# by sha256 first, the DUST guard and watchdog (nothing is deleted by this script).
#   rg      sbatch --nodes=6 --time=08:00:00 Maxwell/b9_l12.sh <frozen worktree> rg
#           the resource gate: a FRESH directory, --stop-after=r0; judge rg
#   resume  sbatch --nodes=6 Maxwell/b9_l12.sh <frozen worktree> resume <rg job id>
#           --resume of that directory to the end; the byte ledger, the projection against F-5's emit;
#           judge full
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
WT=$1; MODE=$2; L=12; N=32; K=5
MAIN=/data/dust/user/gdian/bootstrap-rules
[ -d "$WT" ] && [ "$(readlink -f "$WT")" != "$(readlink -f $MAIN)" ] || { echo "usage: $0 <frozen worktree> rg|resume [rg job]"; exit 2; }
case "$MODE" in rg) RGJOB=$SLURM_JOB_ID;; resume) RGJOB=$3; [ -n "$RGJOB" ] || { echo "resume needs the rg job id"; exit 2; };; *) echo "mode rg|resume"; exit 2;; esac
SCRATCH=/data/dust/user/gdian/scratch_t2
EVID=$MAIN/scientific_log/barren_fibres/evidence/b9_l12; mkdir -p "$EVID"
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 BOOTSTRAP_RULES_PACKED_INPUT=1 BOOTSTRAP_RULES_FLAT_KNOWN=1 \
       BOOTSTRAP_RULES_OUT_DIR=$SCRATCH/b9_l12_art
mkdir -p "$BOOTSTRAP_RULES_OUT_DIR"
cd "$WT" || exit 1
[ -e data ] || ln -s $MAIN/data data
EXPREL=scientific_log/barren_fibres/evidence/b9_plan/wp4/expected_B9_L12.json
git diff --quiet HEAD -- scripts src tests Maxwell scientific_log/barren_fibres/evidence/b9 scientific_log/barren_fibres/evidence/b9_plan/wp4 \
  && [ -z "$(git status --porcelain --untracked-files=all -- scripts src tests Maxwell scientific_log/barren_fibres/evidence/b9 scientific_log/barren_fibres/evidence/b9_plan/wp4)" ] \
  || { echo "REFUSE: worktree dirty (scripts, src, tests, Maxwell, the judges or the expectation)"; exit 3; }
(cd "$(dirname $EXPREL)" && sha256sum -c MANIFEST_B9_L12.sha256) || { echo "REFUSE: the expectation does not match its manifest"; exit 3; }
python -c "import sys, os; sys.path.insert(0, 'scripts'); import pipeline_prototype, bootstrap_rules; p = os.path.realpath(bootstrap_rules.__file__); w = os.path.realpath('src') + os.sep; sys.exit(0 if p.startswith(w) else 'bootstrap_rules resolves to ' + p + ', not the frozen ' + w)" || { echo "REFUSE: the frozen worktree's src/ is not what the scripts import"; exit 5; }
CMT=$(git rev-parse --short HEAD)
EXP=$WT/$EXPREL
TAG="b9_${RGJOB}"
SHDIR=$SCRATCH/op${L}_${TAG}_N${N}
EMIT_OUT=$MAIN/data/emit_L${L}_${TAG}.tsv
cp "$EXP" "$EVID/expected_B9_L12_frozen_${MODE}_${SLURM_JOB_ID}.json"
echo "=== $MODE: nodes $SLURM_JOB_NODELIST cpus/node $SLURM_JOB_CPUS_PER_NODE, worktree @ $CMT, L = $L, N = $N on K = $K, job $SLURM_JOB_ID, run dir $SHDIR"
echo "=== expectation sha256 $(sha256sum "$EXP" | cut -c1-64)"; date
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null | sed 's/^/coordinator governor: /'
jq_() { python -c "import json,sys; d=json.load(open('$EXP')); print(eval(sys.argv[1]))" "$1"; }
INJ=$WT/$(jq_ 'd["launch"]["inject_values"]["path"]')
[ "$(sha256sum "$INJ" | cut -c1-64)" = "$(jq_ 'd["launch"]["inject_values"]["sha256"]')" ] || { echo "REFUSE: $INJ does not hash to the expectation"; exit 4; }
# ---- DUST before the job, and the watchdog (F-5's: samples, never deletes, scancels only at the hard stop,
#      FAILS CLOSED on an unreadable quota)
quota_g() { my-quota 2>/dev/null | awk '$1=="dust"{v=$3; u=substr(v,length(v)); n=substr(v,1,length(v)-1)+0;
            if(u=="T") n*=1024; else if(u=="M") n/=1024; else if(u=="K") n/=1048576; printf "%.1f", n}'; }
HARDSTOP=800
Q0=$(quota_g); echo "DUST before: ${Q0} GiB of 1024 (hard stop ${HARDSTOP})"
case "$Q0" in ''|*[!0-9.]*) echo "REFUSE: my-quota returned '${Q0}'"; exit 4;; esac
awk -v q="$Q0" -v h="$HARDSTOP" 'BEGIN{exit !(q < h - 460)}' || { echo "REFUSE: DUST at ${Q0} GiB leaves less than 460 GiB under the ${HARDSTOP} GiB hard stop"; exit 4; }
WDOG_LOG=$EVID/dust_${MODE}_${SLURM_JOB_ID}.tsv
( while :; do printf '%s\t%s\n' "$(date +%s)" "$(quota_g)" >> "$WDOG_LOG"
    Q=$(tail -1 "$WDOG_LOG" | cut -f2)
    case "$Q" in ''|*[!0-9.]*) echo "WATCHDOG: my-quota returned '${Q}'; scancel $SLURM_JOB_ID" | tee -a "$WDOG_LOG"; scancel "$SLURM_JOB_ID"; exit 0;; esac
    if awk -v q="$Q" -v h="$HARDSTOP" 'BEGIN{exit !(q >= h)}'; then
      echo "WATCHDOG: DUST at ${Q} GiB >= ${HARDSTOP} GiB; scancel $SLURM_JOB_ID (nothing is deleted)" | tee -a "$WDOG_LOG"; scancel "$SLURM_JOB_ID"; exit 0
    fi
    sleep 300; done ) &
WDOG=$!
trap 'kill $WDOG 2>/dev/null' EXIT
SHCPUS=8
CPN=$(echo "$SLURM_JOB_CPUS_PER_NODE" | cut -d, -f1 | sed 's/(.*//')
Q=$(( (N + K - 1) / K )); NEED=$(( Q * SHCPUS * 2 ))
echo "layout: q = $Q shards/node x $SHCPUS cpus x 2 threads/core = $NEED logical cpus against $CPN allocated"
[ "$NEED" -le "$CPN" ] || { echo "REFUSE: $NEED > $CPN"; exit 5; }
LINE="--shards=$N --shard-procs=8 --procs=8 --shard-launcher=srun --shard-nodes=$K --shard-cpus=$SHCPUS \
--shard-threads-per-core=1 --shard-dir=$SHDIR --reclaim --checkpoint=$SHDIR.ck.v18 --inject-values=$INJ \
--post-s-sweep --presat --presat-audit --budget=0 --no-truth --emit=$EMIT_OUT --out-tag=$TAG"
LOGF=$EVID/L${L}_${TAG}_${MODE}_${SLURM_JOB_ID}.log
if [ $MODE = rg ]; then
  [ -e "$SHDIR" ] && { echo "REFUSE: $SHDIR exists (the resource gate starts a fresh directory)"; exit 3; }
  EXTRA="--stop-after=r0"
else
  [ -f "$SHDIR/round001_r0/CLOSED.json" ] || { echo "REFUSE: $SHDIR has no closed r0 to resume from"; exit 3; }
  EXTRA="--resume"
fi
echo "=== owner_pipeline.py $L $LINE $EXTRA"
/usr/bin/time -v -o "$EVID/L${L}_${TAG}_${MODE}_${SLURM_JOB_ID}.time" python scripts/owner_pipeline.py $L $LINE $EXTRA > "$LOGF" 2>&1; RC=$?
date; grep Elapsed "$EVID/L${L}_${TAG}_${MODE}_${SLURM_JOB_ID}.time"
echo "rc=$RC: $(grep '^SHAS\|^P(L)\|^L=' "$LOGF" | tail -3)"
sleep 20   # let sacct see the finished steps
sacct -j "$SLURM_JOB_ID" --format=JobID%24,MaxRSS,Elapsed,State -n -P > "$EVID/sacct_${MODE}_${SLURM_JOB_ID}.txt"   # '|' kept: a blank MaxRSS stays a blank field (round 14)
OK=1
if [ $MODE = rg ]; then
  python $WT/scientific_log/barren_fibres/evidence/b9/judge_b9_l12.py rg "$SHDIR" \
      "$BOOTSTRAP_RULES_OUT_DIR/owner_L${L}_${TAG}_stopped.json" "$LOGF" "$EVID/sacct_${MODE}_${SLURM_JOB_ID}.txt" \
      "$EVID/L${L}_${TAG}_${MODE}_${SLURM_JOB_ID}.time" "$EXP" --out="$EVID/judge_rg_${SLURM_JOB_ID}.json" || OK=0
  cp "$BOOTSTRAP_RULES_OUT_DIR/owner_L${L}_${TAG}_stopped.json" "$EVID/" 2>/dev/null
else
  python scripts/owner_bytes_ledger.py "$SHDIR" --out="$EVID/ledger_L${L}_${TAG}.json" > "$EVID/ledger_L${L}_${TAG}.txt" 2>&1
  PEAK=$(python -c "import json; d=json.load(open('$EVID/ledger_L${L}_${TAG}.json')); print(round(d['reclaim_measured']['peak_alloc']/2**30,2))" 2>/dev/null)
  echo "LEDGER: measured peak ${PEAK:-?} GiB (K-1': 455)"
  if [ -s "$EMIT_OUT" ]; then
    REF=$WT/$(jq_ 'd["launch"]["reference_emit"]["path"]')
    [ "$(sha256sum "$REF" | cut -c1-64)" = "$(jq_ 'd["launch"]["reference_emit"]["sha256"]')" ] || { echo "REFUSE: the reference emit does not hash to the expectation"; OK=0; }
    echo '{}' > "$EVID/allowed_new_${TAG}.json"
    python scripts/emit_projection.py "$EMIT_OUT" "$REF" --allowed-new="$EVID/allowed_new_${TAG}.json" \
        --out="$EVID/projection_L${L}_${TAG}.json"; echo "projection rc=$?"
  fi
  cp "$BOOTSTRAP_RULES_OUT_DIR/owner_L${L}_${TAG}.json" "$EVID/" 2>/dev/null
  python $WT/scientific_log/barren_fibres/evidence/b9/judge_b9_l12.py full "$SHDIR" \
      "$BOOTSTRAP_RULES_OUT_DIR/owner_L${L}_${TAG}.json" "$BOOTSTRAP_RULES_OUT_DIR/owner_L${L}_${TAG}_stopped.json" \
      "$EVID/projection_L${L}_${TAG}.json" "$EXP" --out="$EVID/judge_full_${SLURM_JOB_ID}.json" || OK=0
fi
echo "B-9 L=$L $MODE $([ $OK = 1 ] && echo PASS || echo FAIL) (job $SLURM_JOB_ID, worktree $CMT; expectation sha256 $(sha256sum "$EXP" | cut -c1-16))"; date
[ $OK = 1 ] || exit 1
