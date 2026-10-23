#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --job-name=l13_nz_build12
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --exclude=max-wn110
# The twelve-loop input of the 13-loop run (docs/REPRODUCE.md, step 0.3): the nonzero loop-12 graphs, packed
# (PKLNZ001), carrying the RELEASED twelve-loop coefficients, i.e. the published nonzero values with the one
# correction of the paper's section 7, 1a4288ab6ca6491056e7cfa7bee30870: 57/8 -> 25/8.
#   the graphs (embeddings and order): the published data/f_graphs/f_graph_12.parquet;
#   the values: the released $N4_RELEASE/f_graphs/f_graph_12.parquet (default data/release;
#               `bash scripts/fetch_release.sh data/release 12`), checked against its SHA256SUMS, each row digested.
# Writes loop_12.pkl0 and loop_12.idx in $N4_NZ_DIR (default data/packed_loops_nz), refusing existing ones.
# Checks: (i) 35,503,735 rows, nonzero only, 1a4288ab... carrying 25/8; (ii) the differ report is exactly that
# digest, 57/8 -> 25/8; (iii) the index is 852,089,696 B and opens; (iv) the builder's re-stream verification
# passed; (v) both files are byte for byte the input of the 13-loop run (reference/nz/loop_12.sha256).
# Refuses: a worktree not frozen at <commit>, < 30 GB free on DUST.
#   sbatch jobs/maxwell/l13_nz_build12.sh <frozen worktree> <commit>
unset LD_PRELOAD
for _v in $(compgen -e | grep '^BOOTSTRAP_RULES_\|^PIPELINE_'); do unset "$_v"; done
unset PYTHONOPTIMIZE
source ${N4_ROOT:-$PWD}/jobs/maxwell/activate_module.sh
WT=$(readlink -f "$1"); EXPECT=$2
MAIN=${N4_ROOT:-$PWD}
{ [ -d "$WT" ] && [ -n "$EXPECT" ] && [ "$WT" != "$(readlink -f $MAIN)" ]; } || { echo "usage: $0 <frozen wt> <commit> (never the live checkout)"; exit 2; }
H=$(git -C "$WT" rev-parse HEAD) || exit 2
[ "$H" = "$(git -C "$WT" rev-parse "$EXPECT^{commit}")" ] || { echo "REFUSED: $WT is at $H, not $EXPECT"; exit 3; }
[ -f "$WT/.frozen_commit" ] && [ "$(cat "$WT/.frozen_commit")" = "$H" ] || { echo "REFUSED: $WT/.frozen_commit is not $H"; exit 3; }
[ -z "$(git -C $WT status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $WT has tracked changes"; exit 3; }
NZ=$(readlink -f "${N4_NZ_DIR:-$MAIN/data/packed_loops_nz}")
REL=$(readlink -f "${N4_RELEASE:-$MAIN/data/release}")
for f in loop_12.pkl0 loop_12.idx; do [ -e "$NZ/$f" ] && { echo "REFUSED: $NZ/$f exists"; exit 3; }; done
USED=$(my-quota 2>/dev/null | awk '$1=="dust"{print $3}')
case "$USED" in *G) FREE=$(python -c "print(int(1024 - float('${USED%G}')))");; *T) FREE=$(python -c "print(int(1024 * (1 - float('${USED%T}'))))");; *) FREE=-1;; esac
[ "$FREE" -ge 30 ] 2>/dev/null || { echo "REFUSED: DUST used '$USED', free ${FREE} GB < 30 GB"; exit 3; }
[ -e "$WT/data" ] || ln -s $MAIN/data "$WT/data"
DIFFER=1a4288ab6ca6491056e7cfa7bee30870
LOG=${N4_WORK:-$MAIN/work}/nz12_$SLURM_JOB_ID
mkdir -p "$(dirname $LOG)" && mkdir "$LOG" || { echo "REFUSED: $LOG exists"; exit 3; }
export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 BOOTSTRAP_RULES_PACKED_NZ_DIR=$NZ
echo "=== node $SLURM_JOB_NODELIST, job $SLURM_JOB_ID; worktree @ $H; DUST used $USED; out $NZ"; date
(cd "$REL" && grep -E '  f_graphs/f_graph_12\.parquet$' SHA256SUMS | sha256sum -c -) \
  || { echo "REFUSED: $REL/f_graphs/f_graph_12.parquet is not the released file"; exit 3; }
(cd $WT && /usr/bin/time -v -o "$LOG/build.time" python scripts/packed_input.py build-nonzero 12 \
    --values="$REL/f_graphs/f_graph_12.parquet" --expect-differ=$DIFFER > "$LOG/build.log" 2>&1)
rc=$?
tail -20 "$LOG/build.log"
grep -E "Elapsed|Maximum resident" "$LOG/build.time"
OK=1; [ $rc = 0 ] || OK=0
(cd $WT && python - "$DIFFER" <<'PYEOF') || OK=0
import os, sys
sys.path[:0] = ["scripts", "src"]
import packed_input as P
from fractions import Fraction
d = sys.argv[1]
pk = P.PackedLoop(str(P.NZ_DIR / "loop_12.pkl0"))
idx_path = P.index_path(12, directory=P.NZ_DIR)
idx = P.PackedIndex(idx_path, pk)
j = idx.find(bytes.fromhex(d))
print(f"(i) rows {pk.n:,}; (iii) index {os.path.getsize(idx_path):,} B; {d[:8]} carries {pk.coeffs[j]}; "
      f"file {os.path.getsize(P.NZ_DIR / 'loop_12.pkl0'):,} B")
sys.exit(0 if (pk.n == 35503735 and os.path.getsize(idx_path) == 852089696 and pk.nonzero_only
               and pk.coeffs[j] == Fraction(25, 8)) else 1)
PYEOF
grep -q "differ: 1 digest" "$LOG/build.log" && grep -q "$DIFFER  57/8 -> 25/8" "$LOG/build.log" \
  && echo "(ii) the differ report is exactly $DIFFER 57/8 -> 25/8" || { echo "(ii) differ report not as expected"; OK=0; }
grep -q "re-stream verification: OK" "$LOG/build.log" && echo "(iv) re-stream verification OK" || { echo "(iv) no verification line"; OK=0; }
(cd "$NZ" && sha256sum -c "$WT/reference/nz/loop_12.sha256") && echo "(v) the 13-loop run's input, byte for byte" \
  || { echo "(v) not the 13-loop run's input"; OK=0; }
echo "NZ BUILD12 $([ $OK = 1 ] && echo PASS || echo FAIL) (job $SLURM_JOB_ID)"; date
[ $OK = 1 ] || exit 1
