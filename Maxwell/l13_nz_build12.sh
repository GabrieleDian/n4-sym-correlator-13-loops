#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=l13_nz_build12
#SBATCH --output=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.out
#SBATCH --error=/data/dust/user/gdian/bootstrap-rules/Maxwell/logs/%x_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --exclude=max-wn110
# l13_memory NZ (scientific_log/l13_memory/evidence/nz/PREREG_NZ.md, E-BUILD12): the nonzero-only
# loop-12 input -- the input of P(13) -- built from the published parquet (specs and embeddings) and
# carrying OUR computed loop-12 vector:
#   M-8b's emit (job 25122113), its 35,503,733 nonzero rows, plus
#   C-4's computed injection (job 24896031), whose nonzero rows add the two DT-less graphs
#   5f51da70... 17/4 and 1a4288ab... 25/8 (a digest in both must carry one value).
# The only pre-listed difference from the published values: 1a4288ab6ca6491056e7cfa7bee30870
# (published 57/8, the candidate erratum). Runs ONLY after the gate passed and the owner confirmed
# the values. Refuses: a worktree not frozen at <commit>, an existing loop-12 nonzero file or
# scratch directory, < 30 GB free on DUST.
# Checks: (i) 35,503,735 rows; (ii) the differ report is exactly that digest, 57/8 -> 25/8;
# (iii) the index is 852,089,696 B and opens; (iv) the builder's re-stream verification passed.
#   sbatch Maxwell/l13_nz_build12.sh <frozen worktree> <commit>
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source /data/dust/user/gdian/bootstrap-rules/Maxwell/activate_module.sh
WT=$(readlink -f "$1"); EXPECT=$2
MAIN=/data/dust/user/gdian/bootstrap-rules
{ [ -d "$WT" ] && [ -n "$EXPECT" ] && [ "$WT" != "$(readlink -f $MAIN)" ]; } || { echo "usage: $0 <frozen wt> <commit> (never the live checkout)"; exit 2; }
H=$(git -C "$WT" rev-parse HEAD) || exit 2
[ "$H" = "$(git -C "$WT" rev-parse "$EXPECT^{commit}")" ] || { echo "REFUSED: $WT is at $H, not $EXPECT"; exit 3; }
[ -f "$WT/.frozen_commit" ] && [ "$(cat "$WT/.frozen_commit")" = "$H" ] || { echo "REFUSED: $WT/.frozen_commit is not $H"; exit 3; }
[ -z "$(git -C $WT status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $WT has tracked changes"; exit 3; }
[ -e "$MAIN/data/packed_loops_nz/loop_12.pkl0" ] && { echo "REFUSED: data/packed_loops_nz/loop_12.pkl0 exists"; exit 3; }
USED=$(my-quota 2>/dev/null | awk '$1=="dust"{print $3}')
case "$USED" in *G) FREE=$(python -c "print(int(1024 - float('${USED%G}')))");; *T) FREE=$(python -c "print(int(1024 * (1 - float('${USED%T}'))))");; *) FREE=-1;; esac
[ "$FREE" -ge 30 ] 2>/dev/null || { echo "REFUSED: DUST used '$USED', free ${FREE} GB < 30 GB"; exit 3; }
[ -e "$WT/data" ] || ln -s $MAIN/data "$WT/data"
EMIT=/data/dust/user/gdian/l13_scratch/m8b/L12_25122113/emit_m8bL12_25122113.tsv
INJ=$MAIN/scientific_log/pipeline_completion/evidence/c4/inject_L12_c4_24896031.tsv
DIFFER=1a4288ab6ca6491056e7cfa7bee30870
SCRATCH=/data/dust/user/gdian/l13_scratch/nz/build12_$SLURM_JOB_ID
mkdir -p "$(dirname $SCRATCH)" && mkdir "$SCRATCH" || { echo "REFUSED: $SCRATCH exists"; exit 3; }
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0
echo "=== node $SLURM_JOB_NODELIST, job $SLURM_JOB_ID; NZ @ $H; DUST used $USED"; date
sha256sum "$EMIT" "$INJ" | tee "$SCRATCH/inputs.sha256"
# the value vector: every nonzero digest once, a digest in both files with one value
python - "$EMIT" "$INJ" "$SCRATCH/values_L12.tsv" <<'PYEOF' || { echo "VALUES FAIL"; exit 1; }
import sys
from fractions import Fraction
emit, inj, out = sys.argv[1:]
vals, n_emit = {}, 0
with open(emit, "rb") as fh:
    for line in fh:
        d, _s, v = line.rstrip(b"\n").split(b"\t")
        if v != b"0":
            vals[d] = v
            n_emit += 1
added = 0
with open(inj, "rb") as fh:
    for line in fh:
        d, v = line.rstrip(b"\n").split(b"\t")
        if Fraction(v.decode()) == 0:
            continue
        if d in vals:
            if Fraction(vals[d].decode()) != Fraction(v.decode()):
                sys.exit(f"{d.decode()}: emit {vals[d].decode()} vs injection {v.decode()}")
        else:
            vals[d] = v
            added += 1
with open(out, "wb") as fh:
    for d in sorted(vals):
        fh.write(d + b"\t" + vals[d] + b"\n")
print(f"values: {n_emit:,} nonzero from the emit + {added} from the injection = {len(vals):,}")
sys.exit(0 if (n_emit, added, len(vals)) == (35503733, 2, 35503735) else 1)
PYEOF
(cd $WT && /usr/bin/time -v -o "$SCRATCH/build.time" python scripts/packed_input.py build-nonzero 12 \
    --values="$SCRATCH/values_L12.tsv" --expect-differ=$DIFFER > "$SCRATCH/build.log" 2>&1)
rc=$?
tail -20 "$SCRATCH/build.log"
grep -E "Elapsed|Maximum resident" "$SCRATCH/build.time"
OK=1; [ $rc = 0 ] || OK=0
(cd $WT && python - "$DIFFER" <<'PYEOF') || OK=0
import os, sys
sys.path[:0] = ["scripts", "src"]
import packed_input as P
d = sys.argv[1]
pk = P.PackedLoop(str(P.NZ_DIR / "loop_12.pkl0"))
idx_path = P.index_path(12, directory=P.NZ_DIR)
idx = P.PackedIndex(idx_path, pk)
j = idx.find(bytes.fromhex(d))
print(f"(i) rows {pk.n:,}; (iii) index {os.path.getsize(idx_path):,} B; {d[:8]} carries {pk.coeffs[j]}; "
      f"file {os.path.getsize(P.NZ_DIR / 'loop_12.pkl0'):,} B")
from fractions import Fraction
sys.exit(0 if (pk.n == 35503735 and os.path.getsize(idx_path) == 852089696 and pk.nonzero_only
               and pk.coeffs[j] == Fraction(25, 8)) else 1)
PYEOF
grep -q "differ: 1 digest" "$SCRATCH/build.log" && grep -q "$DIFFER" "$SCRATCH/build.log" && grep -q "57/8 -> 25/8" "$SCRATCH/build.log" \
  && echo "(ii) the differ report is exactly $DIFFER 57/8 -> 25/8" || { echo "(ii) differ report not as pre-registered"; OK=0; }
grep -q "re-stream verification: OK" "$SCRATCH/build.log" && echo "(iv) re-stream verification OK" || { echo "(iv) no verification line"; OK=0; }
echo "NZ BUILD12 $([ $OK = 1 ] && echo PASS || echo FAIL) (job $SLURM_JOB_ID)"; date
[ $OK = 1 ] || exit 1
