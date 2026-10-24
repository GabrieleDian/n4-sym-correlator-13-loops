#!/bin/bash
# gpu_rewrite GR-4, the CPU leg (GR4_PREREG.md): the native/ CPU build and its unit tests (test_inject); per L (11
# first, blind, then 8, 9, 10): G4-d/G4-a the finished run with --export, the adapter, production's triangle closure
# (scripts/triangle_closure.py, unchanged) with 50 controls, the census and emit_vs_published on the completed emit;
# G4-b the stop after S, the stopped closure, the late injection; G4-c the early injection of 64 values at L = 11;
# G4-e the negative controls. Every step's exit code goes to $O/steps.jsonl for harness/gr4_check.py judge.
# Submit FROM A FROZEN WORKTREE, from its root (with its data/ symlink).
# A record of the gate as run: harness/gr4_adapt.py reads GR-4's export format (embedded records), which today's
# plrun (PLEXP02) no longer writes. The current route is jobs/gr8b_endgame.sh (docs/REPRODUCE.md, section 1).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --job-name=gr4_cpu
#SBATCH --constraint=9554
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
R=$(pwd)
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc)
export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread PL_PYTHON=/bin/false
S=${N4_WORK:-$PWD/work}
O=${GR4_OUT:-$S/gr4}
B=${GR4_BUILD:-$S/gr4_build_cpu_$SLURM_JOB_ID}
LOOPS=${GR4_LOOPS:-"11 8 9 10"}; LBIG=${GR4_LBIG:-11}; LCTL=${GR4_LCTL:-10}   # (smaller in a local smoke test only)
H=$R/harness
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $E/bin/python"
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $NPROC | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum reference/gr4/expected_gr4.json
rm -rf $O; mkdir -p $O/in $O/ctl
if [ -z "$GR4_BUILD" ]; then
    cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
    cmake --build $B -j 32 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
    (cd $B && ctest 2>&1 | tee $O/ctest.log | grep -E 'tests passed|tests failed|\*\*\*Failed')
fi
for L in $LOOPS; do $E/bin/python $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin; done

# step <name> <rc> [<log>]: one line of steps.jsonl
step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $O/steps.jsonl; echo "  [$1] exit $2"; }
# run <name> <log> <cmd...>: timed, its exit code recorded
run() {
    local name=$1 log=$2; shift 2
    /usr/bin/time -f "%e s wall, %M KB max RSS" -o $log.time "$@" > $log 2>&1
    local rc=$?
    step $name $rc $log
    return $rc
}
# plr <name> <L> <outdir> <args...>: one plrun
plr() { local name=$1 L=$2 o=$3; shift 3; PL_NZPREV=$O/in/nzprev_L$L.bin run $name $o.log $B/plrun $S/g3/L$L $L $o "$@"; }
closure() { local name=$1 L=$2; shift 2; run L$L.$name $O/L$L/$name.log $PYN scripts/triangle_closure.py $L --procs=$NPROC "$@"; }
census() { run L$2.$1 $O/L$2/$1.log $PYN scripts/nonzero_digest_census.py --loop=$2 --procs=$NPROC --emit=$3 --positive-control --out=$O/L$2/$1.json; }
evp() { run L$2.$1 $O/L$2/$1.log $PYN scripts/emit_vs_published.py --loop=$2 --procs=$NPROC --emit=$3 --out=$O/L$2/$1.json; }
adapt() { local name=$1 log=$2; shift 2; run $name $log $PYN $H/gr4_adapt.py "$@" --procs=$NPROC; }
adapt1() { local name=$1 log=$2; shift 2; run $name $log $PYN $H/gr4_adapt.py "$@"; }
: > $O/steps.jsonl

for L in $LOOPS; do
    echo "## L = $L $(date -Is)"
    d=$O/L$L; mkdir -p $d
    # G4-d / G4-a: the finished run, the adapter, the closure, the census, the values
    plr L$L.final $L $d/cpu_final --export
    adapt L$L.adapt_final $d/adapt_final.log run $d/cpu_final/export/final $d/run_final
    closure clo_final $L --run=$d/run_final --as-unknown=50 --out=$d/clo_final.json --inject-out=$d/inj_final.tsv \
        --emit-out=$d/emit_completed.tsv
    census census_final $L $d/emit_completed.tsv
    evp values_final $L $d/emit_completed.tsv
    # G4-b: stop after S, the stopped closure, the late injection
    plr L$L.stopS $L $d/cpu_S --stop-after=S
    adapt L$L.adapt_S $d/adapt_S.log run $d/cpu_S/export/S $d/run_S
    closure clo_S $L --run=$d/run_S --free-from=$d/run_S --as-unknown=50 --out=$d/clo_S.json --inject-out=$d/inj_S.tsv
    adapt1 L$L.inject_S $d/inject_S.log inject $d/clo_S.json $d/inj_S.tsv $d/run_S $d/late_L$L.bin --repeat=2 --undiscovered
    PL_NZPREV=$O/in/nzprev_L$L.bin run L$L.resumeS $d/cpu_S.resume.log $B/plrun $S/g3/L$L $L $d/cpu_S --resume \
        --late-inject=$d/late_L$L.bin --export
    $E/bin/python $H/gr4_check.py inj $d/cpu_S $d/cpu_final > $d/inj_check.json
done

echo "## G4-c: the early injection at L = $LBIG $(date -Is)"
d=$O/L$LBIG
plr L$LBIG.stopD $LBIG $d/cpu_D --stop-after=D
adapt1 L$LBIG.control $d/control.log control $d/cpu_D/export/D $d/cpu_final/export/final $d/early_L$LBIG.bin --k=64
plr L$LBIG.early $LBIG $d/cpu_early --inject-values=$d/early_L$LBIG.bin --export
adapt L$LBIG.adapt_early $d/adapt_early.log run $d/cpu_early/export/final $d/run_early
closure clo_early $LBIG --run=$d/run_early --as-unknown=50 --out=$d/clo_early.json --inject-out=$d/inj_early.tsv \
    --emit-out=$d/emit_early_completed.tsv
census census_early $LBIG $d/emit_early_completed.tsv
evp values_early $LBIG $d/emit_early_completed.tsv

echo "## G4-e: the negative controls $(date -Is)"
c=$O/ctl; dc=$O/L$LCTL
# NI-1, NI-3 (L = 10): a conflict, then the injection with a stop after P, another file, the adoption
plr NI.c10_stopS $LCTL $c/c10 --stop-after=S
adapt1 NI.conflict_file $c/conflict.log inject $dc/clo_S.json $dc/inj_S.tsv $dc/run_S $c/conflict.bin --repeat=2 --undiscovered --conflict
adapt1 NI.other_file $c/other.log inject $dc/clo_S.json $dc/inj_S.tsv $dc/run_S $c/other.bin --repeat=2
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-1.conflict $c/c10.conflict.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10 --resume --late-inject=$c/conflict.bin
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-1.then_good $c/c10.good.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10 --resume \
    --late-inject=$dc/late_L$LCTL.bin --stop-after=P
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-3.other $c/c10.other.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10 --resume --late-inject=$c/other.bin
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-3.adopt $c/c10.adopt.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10 --resume --export
# NI-2 and NI-4 (L = 10): too late; the identity
plr NI.c10b_stopP $LCTL $c/c10b --stop-after=P
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-2.too_late $c/c10b.late.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10b --resume --late-inject=$dc/late_L$LCTL.bin
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-4.early_on_resume $c/c10b.early.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10b --resume --inject-values=$dc/late_L$LCTL.bin
plr NI-4.late_fresh $LCTL $c/c10c --late-inject=$dc/late_L$LCTL.bin
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run NI-4.both $c/c10b.both.log $B/plrun $S/g3/L$LCTL $LCTL $c/c10b --resume --inject-values=$dc/late_L$LCTL.bin --late-inject=$dc/late_L$LCTL.bin
# NI-4 (L = 11): a run started with the G4-c file, stopped after S; resumed without it, then with it
d=$O/L$LBIG
plr NI-4.e_stopS $LBIG $c/e11s --inject-values=$d/early_L$LBIG.bin --stop-after=S
PL_NZPREV=$O/in/nzprev_L$LBIG.bin run NI-4.e_noflag $c/e11s.noflag.log $B/plrun $S/g3/L$LBIG $LBIG $c/e11s --resume
PL_NZPREV=$O/in/nzprev_L$LBIG.bin run NI-4.e_resume $c/e11s.resume.log $B/plrun $S/g3/L$LBIG $LBIG $c/e11s --resume \
    --inject-values=$d/early_L$LBIG.bin --export
# NI-5 (L = 11): a wrong value injected early
adapt1 NI-5.file $c/perturb.log control $d/cpu_D/export/D $d/cpu_final/export/final $c/early_perturbed.bin --k=64 --perturb
plr NI-5.run $LBIG $c/ni5 --inject-values=$c/early_perturbed.bin
[ -f $c/ni5/emit.bin ] && $E/bin/python $H/gr3_check.py $LBIG --out=$c/ni5 > $c/ni5_gr3check.json 2> $c/ni5_gr3check.err
# M-A1 (L = 11): a wrong known value in the adapter
adapt M-A1.adapt $c/ma1_adapt.log run $d/cpu_final/export/final $c/run_ma1 --mutate-control
run M-A1.closure $c/ma1_closure.log $PYN scripts/triangle_closure.py $LBIG --procs=$NPROC --run=$c/run_ma1 --as-unknown=50 --out=$c/ma1.json
# M-A2 at L = 8 (GR4_PREREG.md Amendment 1: the census's DT-lessness check is quadratic in the graphs missing)
adapt M-A2.adapt $c/ma2_adapt.log run $O/L8/cpu_final/export/final $c/run_ma2 --engine=pure
run M-A2.census $c/ma2_census.log $PYN scripts/nonzero_digest_census.py --loop=8 --procs=$NPROC --emit=$c/run_ma2/emit.tsv \
    --positive-control --out=$c/ma2_census.json

# keep the outputs, not the checkpoints
find $O -maxdepth 3 -type d -name ckpt -exec rm -rf {} +
du -sh $O
echo "# done $(date -Is)"
