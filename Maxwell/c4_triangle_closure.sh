#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=c4_tri
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --exclude=max-wn110
# pipeline_completion C-4 -- the triangle closure as a stage, the RECORD legs, from a FROZEN worktree,
# judged against scientific_log/pipeline_completion/expected_C4.json (read FROM THE WORKTREE, its sha256
# printed and a copy kept beside the verdict). For L = 8..12: scripts/triangle_closure.py on the
# pre-registered certified run (L = 12: F-5, with the free unknowns from the no-injection rehearsal and
# the crosscheck against it), 50 positive controls, the completed emit; then the W-8 census on the
# completed emit (the published loop-L data used THERE only), and the verdict per L.
#   sbatch --mincpus=112 Maxwell/c4_triangle_closure.sh <frozen worktree> [<L> ...]
# (max-wn110 is excluded: its governor was `powersave` during F-5, barrier_floor/notes.md 2026-09-25)
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
WT=$1; shift
[ -d "$WT" ] || { echo "usage: $0 <frozen worktree> [<L> ...]"; exit 2; }
LOOPS=${*:-8 9 10 11 12}
MAIN=/data/dust/user/gdian/bootstrap-rules
SCRATCH=/data/dust/user/gdian/scratch_t2
EVID=$MAIN/scientific_log/pipeline_completion/evidence/c4; mkdir -p "$EVID"
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0
cd "$WT" || exit 1
[ -e data ] || ln -s $MAIN/data data
EXPREL=scientific_log/pipeline_completion/expected_C4.json
git diff --quiet HEAD -- scripts src tests Maxwell $EXPREL \
  && [ -z "$(git status --porcelain --untracked-files=all -- scripts src tests Maxwell $EXPREL)" ] \
  || { echo "REFUSE: worktree dirty (scripts, src, tests, Maxwell or the expectation; tracked or untracked)"; exit 3; }
python -c "import sys, os; sys.path.insert(0, 'src'); import bootstrap_rules; p = os.path.realpath(bootstrap_rules.__file__); w = os.path.realpath('src') + os.sep; sys.exit(0 if p.startswith(w) else 'bootstrap_rules resolves to ' + p + ', not the frozen ' + w)" || { echo "REFUSE: the frozen worktree's src/ is not what the scripts import"; exit 5; }
CMT=$(git rev-parse --short HEAD)
EXP=$WT/$EXPREL
TAG="c4_${SLURM_JOB_ID:-login$(date +%Y%m%d%H%M)}"
cp "$EXP" "$EVID/expected_C4_frozen_${TAG}.json"
PROCS=$(( ${SLURM_CPUS_ON_NODE:-16} * 7 / 8 ))
echo "=== node ${SLURM_JOB_NODELIST:-$(hostname -s)} ($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null) governor), cpus ${SLURM_CPUS_ON_NODE:-?}, procs $PROCS; worktree @ $CMT; loops $LOOPS"
echo "=== expectation $EXP sha256 $(sha256sum "$EXP" | cut -c1-64)"; date
jq_() { python -c "import json,sys; d=json.load(open('$EXP')); print(eval(sys.argv[1]))" "$1"; }
OK=1
for L in $LOOPS; do
  RUN=$SCRATCH/$(basename "$(jq_ "d['runs']['$L']")")
  EXTRA=""
  if [ "$L" = 12 ]; then
    FREE=$SCRATCH/$(basename "$(jq_ "d['runs']['12_free_from']")")
    EXTRA="--free-from=$FREE --crosscheck=$FREE"
  fi
  EMIT_OUT=$SCRATCH/emit_L${L}_${TAG}.tsv
  echo "=== L = $L: run $RUN $EXTRA"; date
  /usr/bin/time -v -o "$EVID/L${L}_${TAG}.time" python scripts/triangle_closure.py $L --run="$RUN" $EXTRA \
      --as-unknown=50 --procs=$PROCS --out="$EVID/L${L}_${TAG}.json" --inject-out="$EVID/inject_L${L}_${TAG}.tsv" \
      --emit-out="$EMIT_OUT" > "$EVID/L${L}_${TAG}.log" 2>&1
  rc=$?
  grep -v 'scans [0-9]' "$EVID/L${L}_${TAG}.log" | tail -12
  grep 'Elapsed\|Maximum resident' "$EVID/L${L}_${TAG}.time"
  [ "$rc" = 0 ] || { echo "L = $L: the stage exited $rc"; OK=0; continue; }
  python scripts/nonzero_digest_census.py --loop=$L --emit="$EMIT_OUT" --positive-control \
      --out="$EVID/census_L${L}_${TAG}.json" > "$EVID/census_L${L}_${TAG}.log" 2>&1
  echo "  census rc=$?: $(tail -1 "$EVID/census_L${L}_${TAG}.log" | cut -c1-200)"
  python - "$EXP" "$L" "$EVID/L${L}_${TAG}.json" "$EVID/census_L${L}_${TAG}.json" "$EVID/inject_L${L}_${TAG}.tsv" <<'PY' || OK=0
import json, sys
sys.path.insert(0, "scripts")
from owner_resident import parse_inject_values
exp, L, res, cen, inj = json.load(open(sys.argv[1])), sys.argv[2], json.load(open(sys.argv[3])), json.load(open(sys.argv[4])), sys.argv[5]
ok = True
def say(tag, good, msg):
    global ok
    ok &= bool(good)
    print(f"  {tag}: {'OK' if good else 'FAIL'} -- {msg}")
U = res["unknowns"]
dt = {h: u["value"] for h, u in U.items() if u["kind"] == "dtless"}
fr = {h: u["value"] for h, u in U.items() if u["kind"] == "free"}
say("P-C4-1", set(dt) == set(exp["dtless"][L]), f"generated DT-less {sorted(dt)} vs {sorted(exp['dtless'][L])}")
extra = set(dt) - set(exp["dtless"][L])
if extra:
    print(f"  K-C4-2 FIRED: DT-less graphs outside the census {sorted(extra)} -- STOP AND REPORT")
want = dict(exp["dtless"][L]); want.update(exp["free"].get(L, {}))
got = dict(dt); got.update(fr)
say("P-C4-2", res["solved"] and got == want, f"values {got} vs {want}; rank {res['rank']} of {len(U)}")
c = res.get("control") or {}
say("P-C4-3", c.get("n") == 50 and not c.get("mismatch"), f"positive control {c.get('n', 0) - len(c.get('mismatch') or {})}/{c.get('n')}")
if L == "12":
    m, fp = parse_inject_values(open(inj).read(), inj)
    say("P-C4-4", fp == exp["inject_equivalence"]["fingerprint"], f"inject fingerprint {fp} vs {exp['inject_equivalence']['fingerprint']}")
    x = res.get("crosscheck") or {}
    say("P-C4-5", x.get("differ") == 0 and x.get("agree", 0) > 0, f"crosscheck {x.get('agree')} agree, {x.get('differ')} differ, {x.get('absent_or_unvalued')} absent")
k = cen.get("campaign") or {}
nd, dl, ex = k.get("dataset_nonzero_not_in_campaign"), k.get("dataset_nonzero_not_in_campaign_dtless"), k.get("campaign_nonzero_not_in_dataset")
say("P-C4-6", nd == 0 and dl == 0 and ex == 0 and cen.get("positive_control") is not None,
    f"census on the completed emit: missing non-DT-less {nd}, DT-less {dl}, extra {ex}")
p = res["passes"]
print(f"  P-C4-7 (informational): pass A {p['A']['graphs']:,} graphs / {p['A']['orbits']:,} orbits, "
      f"pass B {p['B']['graphs']:,} / {p['B']['orbits']:,}, {p['F1_images']} F1 images; "
      f"A+B {p['wall_AB_s']} s, C {p['wall_C_s']} s, total {res['wall_s']} s")
print(f"  L = {L}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
echo "C-4 $([ $OK = 1 ] && echo PASS || echo FAIL) (job ${SLURM_JOB_ID:-login}, worktree $CMT, loops $LOOPS; expectation sha256 $(sha256sum "$EXP" | cut -c1-16))"; date
[ $OK = 1 ] || exit 1
