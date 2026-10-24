#!/bin/bash
# gpu_rewrite GR-7, the CPU leg (GR7_PREREG.md): the native/ CPU build and its unit tests; G7-g no regression at
# L = 8..11 (unchunked, chunked at 256 MiB, a kill and a resume at that budget, L = 11's late route, the nonzero-only
# dataset mode at L = 10, 11); G7-h at L = 10 (all Phase-D unknowns injected early, and a perturbed copy); G7-i at
# L = 10 (NS-1..4, NZ-1, ND-1, NA-1..5); then L = 12 by the late route: --stop-after=S, the adapter, the stopped
# closure, the inject file, a perturbed late file (G7-h), the late resume with --export, the certification, the
# adapter's certified run, the final closure, FV's --recheck, the census and emit_vs_published, NF-1 and NF-2 (a copy
# of the stopped run resumed with the swapped split). Every step's exit code goes to $O/steps.jsonl, every step is
# timed (GNU time); harness/gr7_check.py judge reads $O. Submit FROM A FROZEN WORKTREE, from its root (data/ symlink).
# A record of the gate as run: its adapter (harness/gr4_adapt.py) reads the export format of that build, which
# today's plrun no longer writes. The current route is jobs/l12_endgame.sh (docs/REPRODUCE.md, section 2).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --job-name=gr7_cpu
#SBATCH --constraint=9554|9534
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
R=$(pwd)
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
export CCACHE_DISABLE=1 PATH=$E/bin:$PATH
NPROC=$(nproc)
export OMP_NUM_THREADS=$NPROC OMP_PROC_BIND=spread PL_PYTHON=/bin/false
S=${N4_WORK:-$PWD/work}
O=${GR7_OUT:-$S/gr7}
B=${GR7_BUILD:-$S/gr7_build_cpu_$SLURM_JOB_ID}
LOOPS=${GR7_LOOPS:-"8 9 10 11"}; LBIG=${GR7_LBIG:-11}; LCTL=${GR7_LCTL:-10}; L12=${GR7_L12:-12}   # (smaller: a smoke test)
SECTIONS=${GR7_SECTIONS:-"g h i l12 cv nf2 p8"}                    # (a development run may pick some; the gate runs all)
want() { [[ " $SECTIONS " == *" $1 "* ]]; }
H=$R/harness
EV=$R/reference
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $E/bin/python"
PY=$E/bin/python
echo "# host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | nproc $NPROC | mem $(free -g | awk '/Mem:/{print $2}') GB | commit $(git rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum reference/gr7/expected_gr7.json
my-quota 2>/dev/null | grep dust
rm -rf $O; mkdir -p $O/in $O/ctl $O/L12
if [ -z "$GR7_BUILD" ]; then
    cmake -S native -B $B -DPL_GPU=OFF -DPL_CUDA_INCLUDE=$E/targets/x86_64-linux/include > $B.cmake.log 2>&1 || { cat $B.cmake.log; exit 1; }
    cmake --build $B -j 32 > $B.build.log 2>&1 || { tail -50 $B.build.log; exit 1; }
fi
(cd $B && ctest 2>&1 | tee $O/ctest.log | grep -E 'tests passed|tests failed|\*\*\*Failed')
for L in $LOOPS; do $PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin > /dev/null; done

# step <name> <rc> [<log>]: one line of steps.jsonl
step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
# run <name> <log> <cmd...>: timed, its exit code recorded
run() {
    local name=$1 log=$2; shift 2
    /usr/bin/time -f "%e s wall, %M KB max RSS" -o $log.time "$@" > $log 2>&1
    local rc=$?
    step $name $rc $log
    return $rc
}
# plr <name> <L> <outdir> <args...>: one plrun on the L <= 11 inputs (packed_loops_c1's index)
plr() { local name=$1 L=$2 o=$3; shift 3; PL_NZPREV=$O/in/nzprev_L$L.bin run $name $o.log $B/plrun $S/g3/L$L $L $o "$@"; }
# p12 <name> <outdir> <args...>: one plrun at L = 12 (the NZ dataset and index; nzprev.bin in g3/L12)
p12() { local name=$1 o=$2; shift 2; PL_PACKED_DIR=$R/data/packed_loops_nz run $name $o.log $B/plrun $S/g3/L$L12 $L12 $o "$@"; }
closure() { local name=$1 log=$2; shift 2; run $name $log $PYN scripts/triangle_closure.py $L12 --procs=$NPROC "$@"; }
adapt() { local name=$1 log=$2; shift 2; run $name $log $PYN $H/gr4_adapt.py "$@" --procs=$NPROC; }
adapt1() { local name=$1 log=$2; shift 2; run $name $log $PYN $H/gr4_adapt.py "$@"; }
disk() { echo "{\"at\": \"$1\", \"du\": \"$(du -sh --apparent-size $O 2>/dev/null | cut -f1)\", \"items\": \"$(du -sh --apparent-size $2 2>/dev/null | tr '\t\n' ': ')\"}" >> $O/disk.jsonl; }
: > $O/steps.jsonl; : > $O/disk.jsonl

if want g; then
echo "## G7-g: no regression at L = 8..11 $(date -Is)"
for L in $LOOPS; do
    mkdir -p $O/L$L
    plr L$L.full $L $O/L$L/cpu_full --export; rm -rf $O/L$L/cpu_full/ckpt
done
plr L$LBIG.chunk $LBIG $O/L$LBIG/cpu_chunk --chunk-budget=256MiB; rm -rf $O/L$LBIG/cpu_chunk/ckpt
plr L$LBIG.kill $LBIG $O/L$LBIG/cpu_kill --chunk-budget=256MiB --kill-at=1:stream     # (killed: exit 137)
PL_NZPREV=$O/in/nzprev_L$LBIG.bin run L$LBIG.kill_resume $O/L$LBIG/cpu_kill.resume.log $B/plrun $S/g3/L$LBIG $LBIG \
    $O/L$LBIG/cpu_kill --chunk-budget=256MiB --resume
rm -rf $O/L$LBIG/cpu_kill/ckpt
plr L$LBIG.lateS $LBIG $O/L$LBIG/cpu_late --stop-after=S
PL_NZPREV=$O/in/nzprev_L$LBIG.bin run L$LBIG.late_resume $O/L$LBIG/cpu_late.resume.log $B/plrun $S/g3/L$LBIG $LBIG $O/L$LBIG/cpu_late \
    --resume --late-inject=$EV/gr4/L11/late_L11.bin --export
rm -rf $O/L$LBIG/cpu_late/ckpt
$PY $H/gr4_check.py inj $O/L$LBIG/cpu_late $O/L$LBIG/cpu_full > $O/L$LBIG/late_inj_check.json
for L in $LCTL $LBIG; do
    run L$L.nzsub $O/L$L/nzsub.log $PY $H/gr7_prep.py nzsub $S/g3/L$L $O/in/g3nz_L$L
    PL_NZPREV=$O/in/nzprev_L$L.bin run L$L.nzmode $O/L$L/cpu_nz.log $B/plrun $O/in/g3nz_L$L $L $O/L$L/cpu_nz
    rm -rf $O/L$L/cpu_nz/ckpt
    run L$L.nzmode_cert $O/L$L/cert_nz.log $PY $H/gr7_cert.py $O/L$L/cpu_nz --procs=$NPROC --out=$O/L$L/cert_nz.json
done

fi
if want h; then
echo "## G7-h: the dry run's residual path at L = $LCTL $(date -Is)"
d=$O/L$LCTL
plr L$LCTL.stopD $LCTL $d/cpu_D --stop-after=D
adapt1 L$LCTL.control_all $d/control_all.log control $d/cpu_D/export/D $d/cpu_full/export/final $d/early_all.bin --k=all
plr L$LCTL.early_all $LCTL $d/cpu_early_all --inject-values=$d/early_all.bin
rm -rf $d/cpu_early_all/ckpt
$PY $H/gr3_check.py $LCTL --out=$d/cpu_early_all > $d/early_all_gr3check.json 2> $d/early_all_gr3check.err
adapt1 L$LCTL.control_all_perturbed $d/control_all_perturbed.log control $d/cpu_D/export/D $d/cpu_full/export/final \
    $d/early_all_perturbed.bin --k=all --perturb
plr L$LCTL.early_all_perturbed $LCTL $d/cpu_early_all_perturbed --inject-values=$d/early_all_perturbed.bin
rm -rf $d/cpu_D/ckpt $d/cpu_early_all_perturbed/ckpt

fi
if want i; then
echo "## G7-i: negative controls at L = $LCTL $(date -Is)"
c=$O/ctl
plr NS.stopS $LCTL $c/A --stop-after=S
i=0
for f in ckpt/graphs.seg ckpt/opened.seg ckpt/records.seg barriers.jsonl; do
    i=$((i + 1)); x=$c/NS$i; cp -r $c/A $x
    sz=$(stat -c %s $x/$f)
    $PY -c "
p = '$x/$f'; b = bytearray(open(p, 'rb').read()); b[$sz // 2] ^= 1; open(p, 'wb').write(b)"
    printf 'JUNKJUNK' >> $x/ckpt/records.seg
    (cd $x && find . -type f | sort | xargs sha256sum) > $x.before
    PL_NZPREV=$O/in/nzprev_L$LCTL.bin $B/plrun $S/g3/L$LCTL $LCTL $x --resume > $x.log 2>&1
    step NS-$i $? $x.log
    (cd $x && find . -type f | sort | xargs sha256sum) > $x.after
    cmp -s $x.before $x.after && echo "{\"control\": \"NS-$i\", \"file\": \"$f\", \"unchanged\": true}" >> $c/ns.jsonl \
        || echo "{\"control\": \"NS-$i\", \"file\": \"$f\", \"unchanged\": false}" >> $c/ns.jsonl
    rm -rf $x
done
x=$c/NZ1; cp -r $c/A $x
$PY -c "
b = bytearray(open('$O/in/nzprev_L$LCTL.bin', 'rb').read()); b[-1] ^= 1; open('$c/nzprev_other.bin', 'wb').write(b)"
PL_NZPREV=$c/nzprev_other.bin $B/plrun $S/g3/L$LCTL $LCTL $x --resume > $x.log 2>&1
step NZ-1 $? $x.log
rm -rf $x $c/A
run ND.nzsub $c/nd_nzsub.log $PY $H/gr7_prep.py nzsub $S/g3/L$LCTL $O/in/g3nd_L$LCTL --drop-one
PL_NZPREV=$O/in/nzprev_L$LCTL.bin run ND-1 $c/nd.log $B/plrun $O/in/g3nd_L$LCTL $LCTL $c/nd
rm -rf $c/nd/ckpt
d=$O/L$LCTL
run NA.cert $c/na_cert.log $PY $H/gr7_cert.py $d/cpu_full --procs=$NPROC --out=$c/cert_L$LCTL.json
run NA.cert9 $c/na_cert9.log $PY $H/gr7_cert.py $O/L9/cpu_full --procs=$NPROC --out=$c/cert_L9.json
$PY -c "
import json; j = json.load(open('$c/cert_L$LCTL.json')); j['verdict'] = 'FAIL'; json.dump(j, open('$c/cert_fail.json', 'w'))"
adapt NA.good $c/na_good.log run $d/cpu_full/export/final $c/rd_good --certified=$c/cert_L$LCTL.json
adapt NA-1 $c/na1.log run $d/cpu_full/export/final $c/rd_na1
adapt NA-2 $c/na2.log run $d/cpu_full/export/final $c/rd_na2 --certified=$c/cert_fail.json
adapt NA-3 $c/na3.log run $d/cpu_full/export/final $c/rd_na3 --certified=$c/cert_L9.json
adapt NA-4 $c/na4.log run $d/cpu_full/export/final $c/rd_na4 --certified=$c/cert_L$LCTL.json --mutate-drop
adapt NA-5 $c/na5.log run $d/cpu_full/export/final $c/rd_na5 --certified=$c/cert_L$LCTL.json --mutate-registry
rm -rf $c/rd_*
disk "L<=11 done" "$O/L*"

fi
if want l12; then
echo "## L = $L12 by the late route $(date -Is)"
d=$O/L12
p12 L12.stopS $d/cpu --stop-after=S
disk "L12 stopped after S" "$d/cpu/ckpt/* $d/cpu/export/*"
# the adapted run lives at ONE path, $d/run, as production's run directory does: FV's --recheck requires the stopped
# closure's --run / --free-from to be the certified run's path (triangle_closure.load_recheck)
adapt L12.adapt_S $d/adapt_S.log run $d/cpu/export/S $d/run --input=nonzero
closure L12.clo_S $d/clo_S.log --run=$d/run --free-from=$d/run --out=$d/clo_S.json --inject-out=$d/inj_S.tsv
adapt1 L12.inject_S $d/inject_S.log inject $d/clo_S.json $d/inj_S.tsv $d/run $d/late_L12.bin
# the controls' files: G7-h (the pair's -17/4 alone -> -13/4) and NF (the swapped split)
$PY - $d <<'EOF'
import json, os, sys
d = sys.argv[1]
A, Z = "6f2b1215190e190aeb61ec7e34bc4d9b", "0fef2355e24671be6cea38da4396691a"
rows = [ln.rstrip("\n").split("\t") for ln in open(f"{d}/inj_S.tsv")]
val = dict(rows)
with open(f"{d}/inj_S_perturbed.tsv", "w") as fh:
    for h, v in rows:
        fh.write(f"{h}\t{'-13/4' if h == A else v}\n")
with open(f"{d}/inj_S_swapped.tsv", "w") as fh:
    for h, v in rows:
        fh.write(f"{h}\t{val[Z] if h == A else val[A] if h == Z else v}\n")
cj = json.load(open(f"{d}/clo_S.json"))
cj["unknowns"][A]["value"], cj["unknowns"][Z]["value"] = cj["unknowns"][Z]["value"], cj["unknowns"][A]["value"]
json.dump(cj, open(f"{d}/clo_S_swapped.json", "w"), indent=1)
# NF-2: the same stopped closure as computed on the copy of the stopped run (identical state), named at the copy's path
cj["run"] = cj["free_from"] = os.path.realpath(f"{d}/run_swap")
json.dump(cj, open(f"{d}/clo_S_swapped_nf2.json", "w"), indent=1)
print("control files written:", val.get(A), val.get(Z))
EOF
adapt1 L12.inject_perturbed $d/inject_perturbed.log inject $d/clo_S.json $d/inj_S_perturbed.tsv $d/run $d/late_perturbed.bin
adapt1 L12.inject_swapped $d/inject_swapped.log inject $d/clo_S.json $d/inj_S_swapped.tsv $d/run $d/late_swapped.bin
mv $d/run $d/run_S                                                  # the stopped adapted run kept aside; the final takes its path
cp -a $d/cpu $d/cpu_swap                                            # NF-2's copy of the stopped run
disk "L12 the stopped run copied" "$d/cpu $d/cpu_swap"
sha256sum $d/cpu/barriers.jsonl $d/cpu/ckpt/ckpt.bin > $d/late_perturbed.before
PL_PACKED_DIR=$R/data/packed_loops_nz run L12.late_perturbed $d/late_perturbed.log $B/plrun $S/g3/L$L12 $L12 $d/cpu \
    --resume --late-inject=$d/late_perturbed.bin
sha256sum $d/cpu/barriers.jsonl $d/cpu/ckpt/ckpt.bin > $d/late_perturbed.after
PL_PACKED_DIR=$R/data/packed_loops_nz run L12.resume $d/cpu.resume.log $B/plrun $S/g3/L$L12 $L12 $d/cpu \
    --resume --late-inject=$d/late_L12.bin --export
disk "L12 finished" "$d/cpu/ckpt/* $d/cpu/export/* $d/cpu/emit.bin $d/cpu/records.bin"
run L12.cert $d/cert.log $PY $H/gr7_cert.py $d/cpu --procs=$NPROC --out=$d/cert.json
adapt L12.adapt_final $d/adapt_final.log run $d/cpu/export/final $d/run --certified=$d/cert.json --input=nonzero
closure L12.clo_final $d/clo_final.log --run=$d/run --as-unknown=50 --out=$d/clo_final.json \
    --inject-out=$d/inj_final.tsv --emit-out=$d/emit_completed.tsv
closure L12.recheck $d/recheck.log --run=$d/run --as-unknown=50 --recheck=$d/clo_S.json --out=$d/recheck.json
closure NF-1 $d/nf1.log --run=$d/run --as-unknown=50 --recheck=$d/clo_S_swapped.json --out=$d/nf1.json
if want cv; then
run L12.census $d/census.log $PYN scripts/nonzero_digest_census.py --loop=$L12 --procs=$NPROC --emit=$d/emit_completed.tsv \
    --positive-control --out=$d/census.json
run L12.values $d/values.log $PYN scripts/emit_vs_published.py --loop=$L12 --procs=$NPROC --emit=$d/emit_completed.tsv \
    --out=$d/values.json
fi
rm -rf $d/cpu/ckpt
disk "L12 the end-game done" "$d/*"

fi
if want nf2; then
echo "## NF-2: the swapped split carried by a run $(date -Is)"
PL_PACKED_DIR=$R/data/packed_loops_nz run NF-2.resume $d/nf2.resume.log $B/plrun $S/g3/L$L12 $L12 $d/cpu_swap \
    --resume --late-inject=$d/late_swapped.bin --export
# (Amendment 3) the run's own exit and the dataset's catch are reported; then as at L = 13 (no dataset): the
# certification, the adapter under --without-dataset, FV's re-check -- which must say MISMATCH
cp $d/cpu_swap/summary.json $d/nf2_summary.json 2>/dev/null
if [ -f $d/cpu_swap/export/final/export.json ]; then
    run NF-2.cert $d/nf2_cert.log $PY $H/gr7_cert.py $d/cpu_swap --procs=$NPROC --out=$d/nf2_cert.json
    adapt NF-2.adapt $d/nf2_adapt.log run $d/cpu_swap/export/final $d/run_swap --certified=$d/nf2_cert.json --input=nonzero \
        --without-dataset
    closure NF-2.recheck $d/nf2_recheck.log --run=$d/run_swap --as-unknown=50 --recheck=$d/clo_S_swapped_nf2.json \
        --out=$d/nf2_recheck.json
fi
rm -rf $d/cpu_swap $d/run_swap
fi
if want p8; then
echo "## G7-j (Amendment 2): --test-passes=8 at L = $LBIG and L = $L12 $(date -Is)"
plr L$LBIG.p8 $LBIG $O/L$LBIG/cpu_p8 --test-passes=8; rm -rf $O/L$LBIG/cpu_p8/ckpt
d=$O/L12
p12 L12.p8_stopS $d/cpu_p8 --test-passes=8 --stop-after=S
PL_PACKED_DIR=$R/data/packed_loops_nz run L12.p8_resume $d/cpu_p8.resume.log $B/plrun $S/g3/L$L12 $L12 $d/cpu_p8 \
    --test-passes=8 --resume --late-inject=$d/late_L12.bin --export
disk "L12 P=8 finished" "$d/cpu_p8/ckpt/* $d/cpu_p8/export/*"
$PY $H/gr7_check.py same $d/cpu $d/cpu_p8 > $d/p8_vs_p1.json
rm -rf $d/cpu_p8/ckpt $d/cpu_p8/export/S/*.bin $d/cpu_p8/export/final/*.bin
fi
disk "done" "$O"
my-quota 2>/dev/null | grep dust
echo "# done $(date -Is)"
