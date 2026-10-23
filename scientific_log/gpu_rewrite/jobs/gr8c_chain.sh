#!/bin/bash
# gpu_rewrite GR-8c (GR8C_PREREG.md): one link of the L = 13 job chain (and of its dry run at L = 11).
#   GR8C_LINK=A  a fresh plrun to the stop after barrier 1 (d0, r0; a resume if a checkpoint exists), then the
#                re-projection (harness/gr8c_reproject.py) and its GO / STOP decision
#   GR8C_LINK=B  the end-game (jobs/gr8b_endgame.sh) from `resumeS` to the last stage, GR8C_STAGES
# Environment: GR8C_L, GR8C_D (the end-game directory; plrun's run in $GR8C_D/plrun), GR8C_G3 (plrun's input),
# GR8C_ARGS (the launch line; default the L = 13 one), GR8C_PROJ (a projection json) or GR8C_REFRUN (a run of the same
# L), GR8C_BOUND (GiB, default 631), GR8C_D0="<records>:<registered>" (optional; a colon: sbatch --export splits commas), GR8C_MON_S (monitoring period, default
# 900 s), GR8C_QUOTA_STOP (bytes; the quota guard's threshold, default 0.95e12), and EG_* for link B.
# Exit: 0 done (A: GO), 2 A's decision STOP, 3 refused (a lock: fail closed, a human decides), 10 stopped at a request
# (resubmit the same link), 1 any other failure. The chain lock ($GR8C_D/chain.lock, an atomic mkdir holding the job
# id) is released only by its holder's own exit; a killed link leaves it, and the next link refuses until a human
# removes it (GR-8f's rule, the project notes). A stop is requested by USR1 (#SBATCH --signal=B:USR1@<margin>), by the quota
# guard, or by touching $GR8C_D/stop.request; plrun honours it at its next checkpoint (GR-8g).
# Run FROM A FROZEN WORKTREE's root.
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=768G
#SBATCH --job-name=gr8c_chain
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source scientific_log/gpu_rewrite/jobs/l13_build_env.sh
E=/data/dust/user/gdian/conda/envs/gpu-feasibility
PY=$E/bin/python
H=$R/scientific_log/gpu_rewrite/harness
ME=${SLURM_JOB_ID:-pid$$}
LINK=${GR8C_LINK:?}; L=${GR8C_L:?}; D=${GR8C_D:?}; G3=${GR8C_G3:?}
ARGS=${GR8C_ARGS:-"--chunk-budget=8GiB --test-passes=auto --test-budget=64G --open-spill=256MiB --solve-stream=16777216 --req-spill=4194304 --consume-stream"}
B=${GR8C_BUILD:-$D/build}
STOP=$D/stop.request
mkdir -p $D
echo "# gr8c link $LINK | job $ME | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | L $L | $(date -Is)"

# ---- the chain lock (never stolen)
if ! mkdir $D/chain.lock 2>/dev/null; then
    h=$(cat $D/chain.lock/job 2>/dev/null)
    st=$(sacct -j "${h#pid}" -n -X -o State 2>/dev/null | head -1 | tr -d ' ')
    echo "## REFUSED: the chain lock $D/chain.lock is held by ${h:-an unknown holder} (sacct: ${st:-unknown})."
    echo "## Check the holder; once it is known to be dead: rm -r $D/chain.lock"
    exit 3
fi
echo "$ME" > $D/chain.lock/job
release() { [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ] && rm -r $D/chain.lock; }
rm -f $STOP                                                   # (a new link continues: an old request is spent)
trap 'touch $STOP; echo "## USR1: a stop requested at the next checkpoint ($(date -Is))"' USR1

# ---- monitoring and the quota guard
QSTOP=${GR8C_QUOTA_STOP:-1044549677875}                  # 0.95 TiB (my-quota prints 1024-based units: the review)
mon() {
    while true; do
        q=$(my-quota 2>/dev/null | awk '$1 == "dust" {print $3 "+" $6}')   # (blocks + in_doubt: the quota's lag, GR-8h review)
        qb=$($PY -c "
m = {'K': 2**10, 'M': 2**20, 'G': 2**30, 'T': 2**40, 'P': 2**50}
v = lambda s: int(float(s[:-1]) * m[s[-1]]) if s and s[-1] in m else int(float(s or 0))
print(sum(v(x) for x in '$q'.split('+')) if '$q' else -1)" 2>/dev/null)
        du=$(du -sk $D 2>/dev/null | cut -f1)
        printf '{"t": "%s", "quota": "%s", "quota_bytes": %s, "run_kb": %s}\n' "$(date -Is)" "$q" "${qb:--1}" "${du:-0}" >> $D/monitor.jsonl
        for p in $(pgrep -x plrun -u $USER); do numastat -p $p 2>/dev/null | tail -3 | sed "s/^/$(date +%T) $p /" >> $D/numastat.log; done
        if [ "${qb:--1}" -ge "$QSTOP" ] 2>/dev/null && [ ! -e $STOP ]; then
            touch $STOP; echo "## quota guard: $q >= $QSTOP bytes: a stop requested ($(date -Is))"
        fi
        sleep ${GR8C_MON_S:-900}
    done
}
mon & MON=$!
finish() { kill $MON 2>/dev/null; wait $MON 2>/dev/null; release; echo "## link $LINK exit $1 ($(date -Is))"; exit $1; }
# bg <cmd...>: run in the background and wait, so that the USR1 trap runs at once (bash defers traps for a foreground child)
bg() { "$@" & local p=$!; while true; do wait $p; local rc=$?; if [ $rc -ge 128 ] && kill -0 $p 2>/dev/null; then continue; fi; return $rc; done; }

# ---- the build and the input (once)
if [ ! -x $B/plrun ]; then
    l13_build $B > $D/build.log 2>&1 || { tail -20 $D/build.log; finish 1; }
fi
if [ ! -e $G3/cur.none ]; then
    $PY $H/gr8b_prep.py g3none $L $G3 > $D/prep.log 2>&1 || { tail $D/prep.log; finish 1; }
    sha256sum $G3/prev.rec $G3/prev.val $G3/nzprev.bin > $D/inputs.sha256
fi

case $LINK in
A)
    mkdir -p $D/attempts/$ME
    if [ -e $D/plrun/ckpt/ckpt.bin ]; then RES="--resume"; else RES=""; fi
    bg env PL_NZPREV=$G3/nzprev.bin $B/plrun $G3 $L $D/plrun $RES --stop-after=1 --stop-file=$STOP $ARGS > $D/attempts/$ME/plrun.log 2>&1
    rc=$?
    log=$D/attempts/$ME/plrun.log
    if grep -q "plrun.lock exists" $log; then sed -n '/refusal/,$p' $log | head -5; finish 3; fi
    if grep -q "P(L) STOPPED at a stop request" $log; then finish 10; fi
    grep -q "P(L) STOPPED after barrier 1" $log || { tail -5 $log; finish 1; }
    if [ -n "$GR8C_REFRUN" ]; then SRC="--ref-run=$GR8C_REFRUN"; else SRC="--projected=${GR8C_PROJ:?}"; fi
    D0=""; [ -n "$GR8C_D0" ] && D0="--d0-records=${GR8C_D0%:*} --d0-registered=${GR8C_D0#*:}"   # (records:registered)
    $PY $H/gr8c_reproject.py --run=$D/plrun $SRC --bound=${GR8C_BOUND:-631} $D0 --out=$D/reprojection.json
    case $? in 0) finish 0 ;; 2) echo "## the re-projection says STOP: the chain stops for the owner"; finish 2 ;; *) finish 1 ;; esac
    ;;
B)
    # (the GR-8c review's finding 1) B runs only after A's re-projection said GO; the end-game's L >= 12 settings pinned
    dec=$($PY -c "import json; print(json.load(open('$D/reprojection.json'))['decision'])" 2>/dev/null)
    if [ "$dec" != GO ] && [ "${GR8C_B_WITHOUT_GO:-0}" != 1 ]; then
        echo "## REFUSED: link B needs link A's re-projection to say GO ($D/reprojection.json: ${dec:-absent})"; finish 3
    fi
    # (the GR-8i review's finding 2; GR-8c Amendment 4) a closure hold: while $D/closure.hold exists (the operator writes
    # it, with its reason) link B runs only stages among resumeS and adaptS, set explicitly -- the end-game's closure
    # (cloS) and everything after it wait for the owner's decision
    if [ -e $D/closure.hold ]; then
        held=""
        for s in ${GR8C_STAGES:-default}; do case $s in resumeS|adaptS) ;; *) held="$held $s" ;; esac; done
        if [ -z "${GR8C_STAGES:-}" ] || [ -n "$held" ]; then
            echo "## REFUSED: $D/closure.hold ($(head -1 $D/closure.hold)): only resumeS / adaptS may run (given: '${GR8C_STAGES:-the default list}')"
            finish 3
        fi
    fi
    if [ $L -ge 12 ]; then export EG_INPUT=${EG_INPUT:-nonzero}; fi
    export EG_STOP_CONTROLS=${EG_STOP_CONTROLS:-0} EG_NF2_REAL=${EG_NF2_REAL:-0}
    echo "# link B settings: EG_INPUT=${EG_INPUT:-auto} EG_STOP_CONTROLS=$EG_STOP_CONTROLS EG_NF2_REAL=$EG_NF2_REAL EG_VALUES=${EG_VALUES:-0}"
    mkdir -p $D/attempts/$ME
    for f in $D/*.log; do [ -e "$f" ] && cp -p "$f" $D/attempts/$ME/; done   # (the earlier attempts' logs, kept)
    STAGES=${GR8C_STAGES:-"resumeS adaptS cloS injectS nffiles cleanS late cert cleanck adaptF cleanrecs cloF fv nf1 nf2e"}
    EG_L=$L EG_G3=$G3 EG_OUT=$D EG_B=$B EG_STAGES="$STAGES" EG_ARGS="$ARGS --stop-file=$STOP" EG_NZPREV=$G3/nzprev.bin EG_STOPFILE=$STOP \
        bg bash scientific_log/gpu_rewrite/jobs/gr8b_endgame.sh > $D/attempts/$ME/endgame.log 2>&1
    rc=$?
    cat $D/attempts/$ME/endgame.log
    last=$(ls -t $D/plrun*.log 2>/dev/null | head -1)
    if [ $rc = 0 ]; then finish 0; fi
    if [ $rc = 10 ]; then finish 10; fi                      # (a stop honoured between the end-game's stages)
    if [ -n "$last" ] && grep -q "plrun.lock exists" $last; then sed -n '/refusal/,$p' $last | head -5; finish 3; fi
    if [ -n "$last" ] && grep -q "P(L) STOPPED at a stop request" $last; then finish 10; fi
    finish 1
    ;;
*) echo "unknown link $LINK"; finish 1 ;;
esac
