#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=l13_m8b_l12
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=20:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclude=max-wn110
# l13_memory M-8b (evidence/m8b/PREREG_M8B.md): the L = 12 --presat run of the M-2...M-7 + M-6a.1 binary
# (M-8, job 25120412, was killed in det round 1 by M-6a's n u8; M-6a.1 widened n to u16).
# The certified B-9 run's line (Maxwell/b9_l12.sh: N = 32 on K = 5 shard nodes, 8 procs, --reclaim,
# C-4's injection, --post-s-sweep --presat --presat-audit --budget=0 --no-truth) plus --r0-stripes=4, in
# ONE job: a striped run is not resumable (M-7). The binary is M-6a.1's code commit: the worktree's scripts/
# and src/ must equal b5ea79b's. Judged in-job against the certified run (jobs 25072238 + 25073005).
# KILL on any of:
#   rc != 0; not "P(L) EXACT"; the census not COVERAGE OK;
#   the four shas != the certified run's; the emit's sha256 != data/emit_L12_b9_25072238.tsv's;
#   resumed; r0 / audit not closed as stripes [s, 4], s = 0..3.
# Then the bytes ledger (reclaim MEASURED) and sacct. The DUST watchdog of b9_l12.sh: it samples,
# never deletes, scancels at the hard stop, and fails closed on an unreadable quota.
#   sbatch --nodes=6 Maxwell/l13_m8b_l12.sh <frozen worktree> <commit>
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
WT=$(readlink -f "$1"); EXPECT=$2; L=12; N=32; K=5
BINARY=b5ea79bc95ea875b545bbdcb72dc3318c4448ac4
MAIN=/data/dust/user/gdian/bootstrap-rules
{ [ -d "$WT" ] && [ -n "$EXPECT" ] && [ "$WT" != "$(readlink -f $MAIN)" ]; } || { echo "usage: $0 <frozen wt> <commit> (never the live checkout)"; exit 2; }
H=$(git -C "$WT" rev-parse HEAD) || exit 2
W=$(git -C "$WT" rev-parse "$EXPECT^{commit}") || exit 2
[ "$H" = "$W" ] || { echo "REFUSED: $WT is at $H, not $W"; exit 3; }
[ -f "$WT/.frozen_commit" ] && [ "$(cat "$WT/.frozen_commit")" = "$H" ] || { echo "REFUSED: $WT/.frozen_commit is not $H"; exit 3; }
[ -z "$(git -C $WT status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $WT has tracked changes"; exit 3; }
git -C "$WT" diff --quiet $BINARY HEAD -- scripts src || { echo "REFUSED: scripts/ or src/ at $H differ from M-6a.1's $BINARY"; exit 3; }
[ -e "$WT/data" ] || ln -s $MAIN/data "$WT/data"
REF_SHAS="SHAS: system 7c02e76873aceeb8 content 03555f4cab1996b0 status 078a84cc6d19ff47 values dc3bdebd04d8aa05"
REF_EMIT=$MAIN/data/emit_L12_b9_25072238.tsv
INJ=$WT/scientific_log/pipeline_completion/evidence/c4/inject_L12_c4_24896031.tsv
[ "$(sha256sum "$INJ" | cut -c1-64)" = "3aa4997dea843ba3bef89e558d8c56b1a617454c22a20ce96733249226b35293" ] || { echo "REFUSED: $INJ"; exit 4; }
[ -f "$REF_EMIT" ] || { echo "REFUSED: no $REF_EMIT"; exit 4; }
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 BOOTSTRAP_RULES_PACKED_INPUT=1 BOOTSTRAP_RULES_FLAT_KNOWN=1
SCRATCH=/data/dust/user/gdian/l13_scratch/m8b/L12_$SLURM_JOB_ID
EVID=$MAIN/scientific_log/l13_memory/evidence/m8b/run_$SLURM_JOB_ID
mkdir -p "$(dirname $SCRATCH)" && mkdir "$SCRATCH" && mkdir -p "$EVID" || { echo "REFUSED: $SCRATCH exists"; exit 3; }
export BOOTSTRAP_RULES_OUT_DIR=$SCRATCH BOOTSTRAP_RULES_RECORDS_ROOT=$SCRATCH
quota_g() { my-quota 2>/dev/null | awk '$1=="dust"{v=$3; u=substr(v,length(v)); n=substr(v,1,length(v)-1)+0;
            if(u=="T") n*=1024; else if(u=="M") n/=1024; else if(u=="K") n/=1048576; printf "%.1f", n}'; }
HARDSTOP=850
Q0=$(quota_g); echo "DUST before: ${Q0} GiB of 1024 (hard stop ${HARDSTOP})"
case "$Q0" in ''|*[!0-9.]*) echo "REFUSE: my-quota returned '${Q0}'"; exit 4;; esac
awk -v q="$Q0" -v h="$HARDSTOP" 'BEGIN{exit !(q < h - 200)}' || { echo "REFUSE: DUST at ${Q0} GiB leaves less than 200 GiB under the ${HARDSTOP} GiB hard stop"; exit 4; }
WDOG_LOG=$EVID/dust_watchdog.tsv
( while :; do printf '%s\t%s\n' "$(date +%s)" "$(quota_g)" >> "$WDOG_LOG"
    Q=$(tail -1 "$WDOG_LOG" | cut -f2)
    case "$Q" in ''|*[!0-9.]*) echo "WATCHDOG: my-quota returned '${Q}'; scancel $SLURM_JOB_ID" | tee -a "$WDOG_LOG"; scancel "$SLURM_JOB_ID"; exit 0;; esac
    if awk -v q="$Q" -v h="$HARDSTOP" 'BEGIN{exit !(q >= h)}'; then
      echo "WATCHDOG: DUST at ${Q} GiB >= ${HARDSTOP} GiB; scancel $SLURM_JOB_ID (nothing is deleted)" | tee -a "$WDOG_LOG"; scancel "$SLURM_JOB_ID"; exit 0
    fi
    sleep 300; done ) &
WDOG=$!
trap 'kill $WDOG 2>/dev/null' EXIT
echo "=== nodes $SLURM_JOB_NODELIST, job $SLURM_JOB_ID; worktree @ $H (scripts/ src/ = $BINARY)"; date
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null | sed 's/^/coordinator governor: /'
TAG="m8bL12_${SLURM_JOB_ID}"
LINE="--shards=$N --shard-procs=8 --procs=8 --shard-launcher=srun --shard-nodes=$K --shard-cpus=8 \
--shard-threads-per-core=1 --shard-dir=$SCRATCH/op_$TAG --reclaim --inject-values=$INJ \
--post-s-sweep --presat --presat-audit --budget=0 --no-truth --r0-stripes=4 --emit=$SCRATCH/emit_$TAG.tsv --out-tag=$TAG"
echo "=== owner_pipeline.py $L $LINE"
(cd $WT && /usr/bin/time -v -o "$SCRATCH/$TAG.time" python scripts/owner_pipeline.py $L $LINE > "$SCRATCH/$TAG.log" 2>&1)
rc=$?
date
sleep 20   # let sacct see the finished steps
sacct -j "$SLURM_JOB_ID" --format=JobID%24,MaxRSS,Elapsed,State -n -P > "$EVID/sacct.txt"
OK=1
echo "  rc=$rc: $(grep -m1 '^SHAS' $SCRATCH/$TAG.log)"
grep -E "Elapsed|Maximum resident" "$SCRATCH/$TAG.time"
[ "$rc" = 0 ] && grep -q "P(L) EXACT" "$SCRATCH/$TAG.log" && echo "  P(L) EXACT" || { echo "  NOT rc 0 + EXACT"; OK=0; }
[ "$(grep -m1 '^SHAS' $SCRATCH/$TAG.log)" = "$REF_SHAS" ] && echo "  four shas = the certified L = 12 run's" || { echo "  SHAS DIFFER from the certified run's"; OK=0; }
grep -m1 "COVERAGE OK" $SCRATCH/$TAG.log | sed 's/^ */  /' || { echo "  NO COVERAGE OK"; OK=0; }
E1=$(sha256sum "$SCRATCH/emit_$TAG.tsv" | cut -c1-64); E0=$(sha256sum "$REF_EMIT" | cut -c1-64)
[ "$E1" = "$E0" ] && echo "  emit = the certified run's ($E0)" || { echo "  EMIT DIFFERS ($E1 vs $E0)"; OK=0; }
python - "$SCRATCH/owner_L${L}_$TAG.json" <<'PYEOF' || OK=0
import json, sys
a = json.load(open(sys.argv[1]))
st = {}
for c in a.get("closed") or []:
    if c.get("tag") in ("r0", "audit"):
        st.setdefault(c["tag"], []).append(c.get("stripe"))
want = [[s, 4] for s in range(4)]
ok = st.get("r0") == want and st.get("audit") == want and a.get("adopted") == []
print(f"  stripes {st}; adopted {a.get('adopted')} -> {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
(cd $WT && python scripts/owner_bytes_ledger.py "$SCRATCH/op_$TAG" --out="$EVID/ledger_L12_$TAG.json" > "$EVID/ledger_L12_$TAG.txt" 2>&1)
tail -4 "$EVID/ledger_L12_$TAG.txt"
du -sk "$SCRATCH/op_$TAG" | sed 's/^/  run directory KiB at the end: /'
find "$SCRATCH/op_$TAG" -name 'log_shard*.txt' -exec grep -h "the largest n this task encoded" {} + 2>/dev/null \
  | awk '{n=$9+0; if(n>m)m=n; c++} END{printf "  records: the largest n encoded = %d (over %d task logs; M-6a.1 instrument)\n", m, c}' | tee "$EVID/record_n_max.txt"
cp "$SCRATCH/owner_L${L}_$TAG.json" "$SCRATCH/$TAG.time" "$EVID/"
grep -v "^\s*$" "$SCRATCH/$TAG.log" | tail -60 > "$EVID/${TAG}_log_tail.txt"
echo "M-8b L=12 RUN $([ $OK = 1 ] && echo PASS || echo FAIL) (job $SLURM_JOB_ID)"; date
[ $OK = 1 ] || exit 1
