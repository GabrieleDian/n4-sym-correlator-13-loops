#!/bin/bash
# gpu_rewrite GR-8b (GR8B_PREREG.md §5): the end-game of a plrun run for any L, by the late route, in stages, with FV and
# its controls as REQUIRED stages and the disk's deletions at fixed points. Called from a job script (the GR-8b gate,
# later GR-8c) FROM A FROZEN WORKTREE's root (the data/ symlink), with the environment:
#   EG_L            the loop
#   EG_G3           plrun's input directory (cur.none for a run without a loop-L dataset)
#   EG_OUT          the end-game's directory: plrun/ (the run), run/ (the ONE adapted path FV binds), the closures' jsons
#   EG_B            the build directory holding plrun
#   EG_NZPREV       PL_NZPREV (default $EG_G3/nzprev.bin)
#   EG_ARGS         extra plrun arguments for both invocations (e.g. --test-passes=auto --test-budget=128G)
#   EG_STOP_CONTROLS  the stopped closure's --as-unknown (0: none, as GR-7 / LI at L = 12; 50 as GR-4 at L = 11)
#   EG_INPUT        the adapter's --input (auto | full | nonzero; nonzero at L >= 12)
#   EG_PACKED       PL_PACKED_DIR for plrun (a dataset run's loop_<L>.idx; unused without a dataset)
#   EG_NF2_REAL     1: also the real NF-2 (a copy of the stopped run resumed with the wrong split; ~the stopped
#                   checkpoint's size more disk), as at L = 12 in the gate
#   EG_VALUES       1: emit_vs_published on the completed emit (a loop with a dataset)
#   EG_VALUES_EXPECT  its --expect-differ (<digest>:<value>,...): at L = 12, 1a4288ab6ca6491056e7cfa7bee30870:25/8
#   EG_STAGES       the stages to run (default: all of them, in order); a stage already in $EG_OUT/stages.done is skipped,
#                   and a stage that did not finish re-enters from scratch (the adapters remove their partial run/)
#   EG_STEPS        steps.jsonl to append to (default $EG_OUT/steps.jsonl); EG_PROCS (default nproc)
#   GR-11 (GR11_PREREG.md) -- the free families' injection and the end-game without production's closure:
#   EG_FAMILY       famS / famcheck: the family npz (GR-8k's family.npz at L = 13; gr11_fam.py synth's at the gate)
#   EG_S            famS / famcheck: "<s_large>,<s_small>" (-1/2,-7/4 at L = 13: GR-10 / GR-10b)
#   EG_FAM_FLAGS    famS: extra flags (--known-ok: the L = 11 control's family of known graphs)
#   EG_FAM_ROWS     famcheck: the emit rows expected at the injection's barrier (default: the member count)
#   EG_NFMUT_FILE   nfmut: the mutant late file (default $EG_OUT/late_mut.bin)
#   EG_NFMUT_EXPECT nfmut: the refusal expected (an extended regex; default the dry run's parked-record residual)
#   EG_PLTRI_BUILD  trifinal: pltri's build directory (default $EG_OUT/build_pltri, built on the node if absent)
#   EG_TRI_BUDGET   trifinal: pltri's --budget-gib (default 280)
# Every stage's exit goes to steps.jsonl; Python stages run under harness/pss_sample.py (<log>.pss.json); disk.jsonl
# records every artifact's bytes after each stage. The script exits 1 at the first stage that fails or whose
# outcome is not the expected one (FV PASS, NF-1 REFUSED, NF-2 MISMATCH).
R=$(pwd)
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
PY=$E/bin/python
PYN="env BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0 $PY"
H=$R/harness
L=$EG_L; G3=$EG_G3; d=$EG_OUT; B=$EG_B
NZP=${EG_NZPREV:-$G3/nzprev.bin}
PROCS=${EG_PROCS:-$(nproc)}
STEPS=${EG_STEPS:-$d/steps.jsonl}
STAGES=${EG_STAGES:-"stopS adaptS cloS injectS nffiles cleanS late cert cleanck adaptF cleanrecs cloF values fv nf1 nf2e nf2"}   # (GR-8c: resumeS for a run stopped earlier)
INPUT=${EG_INPUT:-auto}
mkdir -p $d
touch $d/stages.done
step() { printf '{"step": "%s", "exit": %s, "log": "%s"}\n' "$1" "$2" "$3" >> $STEPS; echo "  [$1] exit $2 | $(date +%T)"; }
run() { local name=$1 log=$2; shift 2; /usr/bin/time -f "%e s wall, %M KB max RSS" -o $log.time "$@" > $log 2>&1; local rc=$?; step $name $rc $log; return $rc; }
prun() { local name=$1 log=$2; shift 2; run $name $log $PY $H/pss_sample.py $log.pss.json -- "$@"; }
disk() {
    { printf '{"at": "%s", "items": {' "$1"; local first=1
      for x in $d/* $d/plrun/* $d/plrun/ckpt/* $d/plrun/export/*; do [ -e "$x" ] || continue
        [ $first = 1 ] && first=0 || printf ', '; printf '"%s": %s' "${x#$d/}" "$(du -sb --apparent-size "$x" | cut -f1)"; done
      printf '}}\n'; } >> $d/disk.jsonl
}
fail() { echo "## end-game FAILED at $1: $2"; step "endgame_failed_$1" 1 "$2"; exit 1; }
want() {
    [[ " $STAGES " == *" $1 "* ]] && ! grep -qx "$1" $d/stages.done || return 1
    # GR-8c (the review's finding 2): a stop requested (EG_STOPFILE) is honoured before a stage starts, Python ones too
    if [ -n "$EG_STOPFILE" ] && [ -e "$EG_STOPFILE" ]; then
        echo "## end-game: a stop requested before stage $1 ($EG_STOPFILE)"; step "eg.stop_before_$1" 10 "$EG_STOPFILE"; exit 10
    fi
    return 0
}
done_() { echo "$1" >> $d/stages.done; disk "after $1"; }
PLRUN="env PL_NZPREV=$NZP PL_PACKED_DIR=${EG_PACKED:-} $B/plrun $G3 $L"   # (a command, not a function: run times it)
closure() { local name=$1 log=$2; shift 2; prun $name $log $PYN scripts/triangle_closure.py $L --procs=$PROCS "$@"; }
SC=""; [ "${EG_STOP_CONTROLS:-0}" != 0 ] && SC="--as-unknown=$EG_STOP_CONTROLS"
echo "## end-game L = $L: $G3 -> $d | stages: $STAGES | $(date -Is)"

if want stopS; then
    run eg.stopS $d/plrun.log $PLRUN $d/plrun --stop-after=S $EG_ARGS || fail stopS "plrun exit"
    grep -q "P(L) STOPPED after S" $d/plrun.log || fail stopS "no STOPPED line"
    done_ stopS
fi
if want resumeS; then        # GR-8c: a run stopped earlier by its own job (the chain's link A) continued to Phase S's end
    run eg.resumeS $d/plrun.resumeS.log $PLRUN $d/plrun --resume --stop-after=S $EG_ARGS || fail resumeS "plrun exit"
    grep -q "P(L) STOPPED after S" $d/plrun.resumeS.log || fail resumeS "no STOPPED after S line"
    done_ resumeS
fi
if want adaptS; then
    rm -rf $d/run                                         # (GR-8d: a stage not done re-enters from scratch)
    prun eg.adaptS $d/adapt_S.log $PYN $H/gr8b_adapt.py run $d/plrun/export/S $d/run --input=$INPUT --procs=$PROCS || fail adaptS "exit"
    done_ adaptS
fi
if want cloS; then
    closure eg.cloS $d/clo_S.log --run=$d/run --free-from=$d/run $SC --out=$d/clo_S.json --inject-out=$d/inj_S.tsv || fail cloS "exit"
    done_ cloS
fi
if want injectS; then
    run eg.injectS $d/inject_S.log $PYN $H/gr8b_adapt.py inject $d/clo_S.json $d/inj_S.tsv $d/run $d/late.bin || fail injectS "exit"
    done_ injectS
fi
# the free unknowns of the stopped closure: FV and NF re-check them. A report that cannot be read is a failure, never
# "no free unknown"; without one (the families' route at L = 13, no cloS), FV and NF must not have been asked for.
NFREE=0
if [ -e $d/clo_S.json ]; then
    NFREE=$($PY $H/gr8b_check.py free $d/clo_S.json) || fail nffiles "$d/clo_S.json cannot be read"
else
    for st_ in nffiles fv nf1 nf2e nf2; do
        [[ " $STAGES " == *" $st_ "* ]] && ! grep -qx "$st_" $d/stages.done && fail $st_ "$st_ asked for without $d/clo_S.json"
    done
fi
if want nffiles; then
    if [ "$NFREE" -gt 0 ]; then
        $PY $H/gr8b_check.py nffiles $d/clo_S.json $d/inj_S.tsv $d $d/run_swap > $d/nffiles.json || fail nffiles "exit"
        if [ "${EG_NF2_REAL:-0}" = 1 ]; then
            run eg.inject_swapped $d/inject_swapped.log $PYN $H/gr8b_adapt.py inject $d/clo_S.json $d/inj_S_swapped.tsv $d/run \
                $d/late_swapped.bin || fail nffiles "inject_swapped"
            cp -a $d/plrun $d/plrun_swap || fail nffiles "copy of the stopped run"
        fi
    else
        echo "  (no free unknown: FV and NF have nothing to re-check)"; step eg.nffiles_skipped 0 "no free unknown"
    fi
    done_ nffiles
fi
if want famS; then            # GR-11: the families' values -> late.bin (and late_mut.bin, nfmut's mutant)
    : ${EG_FAMILY:?famS needs EG_FAMILY} ${EG_S:?famS needs EG_S}
    rm -f $d/late.bin $d/late_mut.bin $d/famS.json
    prun eg.famS $d/famS.log $PYN $H/gr11_fam.py inject --family=$EG_FAMILY --run=$d/run --s=$EG_S --out-dir=$d \
        --procs=$PROCS $EG_FAM_FLAGS || fail famS "exit"
    done_ famS
fi
ckpt_listing() { (cd $d/plrun/ckpt && for f in $(ls -A); do printf '%s %s\n' "$f" "$(stat -c %s "$f")"; done && sha256sum ckpt.bin); }
if want nfmut; then           # GR-11: the dry run's positive control on the real run -- refused, nothing changed, no lock
    ckpt_listing > $d/nfmut_ckpt_before.txt
    run eg.nfmut $d/plrun.nfmut.log $PLRUN $d/plrun --resume --late-inject=${EG_NFMUT_FILE:-$d/late_mut.bin} $EG_ARGS
    rc=$?
    ckpt_listing > $d/nfmut_ckpt_after.txt
    [ $rc = 3 ] || fail nfmut "plrun exit $rc, not 3 (a refusal)"
    grep -Eq "${EG_NFMUT_EXPECT:-would have every member valued with a residual of}" $d/plrun.nfmut.log || fail nfmut "not the expected refusal"
    cmp -s $d/nfmut_ckpt_before.txt $d/nfmut_ckpt_after.txt || fail nfmut "ckpt/ changed"
    [ ! -e $d/plrun/ckpt/plrun.lock ] || fail nfmut "plrun.lock left behind"
    done_ nfmut
fi
if want cleanS; then         # the S export and the S adapted directory: the closure's json and the inject file carry on
    rm -rf $d/run_S; mv $d/run $d/run_S && rm -rf $d/run_S && rm -f $d/plrun/export/S/*.bin
    done_ cleanS
fi
if want late; then
    run eg.late $d/plrun.resume.log $PLRUN $d/plrun --resume --late-inject=$d/late.bin --export $EG_ARGS || fail late "plrun exit"
    grep -q "P(L) RUN END" $d/plrun.resume.log || fail late "no RUN END"
    done_ late
fi
if want cert; then
    prun eg.cert $d/cert.log $PY $H/gr8b_cert.py $d/plrun --procs=$PROCS --out=$d/cert.json || fail cert "not PASS"
    done_ cert
fi
if want cleanck; then        # every checkpoint file but recs.seg and graphs.seg (the final export's records and slots)
    # (GR-8f review: no lock removed here -- a lock a kill left is for a human to judge)
    rm -f $d/plrun/ckpt/opened.seg $d/plrun/ckpt/records.seg $d/plrun/ckpt/ckpt.bin $d/plrun/ckpt/*.spill $d/plrun/ckpt/r0side.bin
    done_ cleanck
fi
if want adaptF; then
    rm -rf $d/run                                         # (GR-8d: a stage not done re-enters from scratch)
    prun eg.adaptF $d/adapt_final.log $PYN $H/gr8b_adapt.py run $d/plrun/export/final $d/run --certified=$d/cert.json \
        --input=$INPUT --procs=$PROCS || fail adaptF "exit"
    done_ adaptF
fi
if want dtlessF; then         # GR-11: the DT-less graphs of the final vector (GR-8j's mapped script; production's closure does not fit at L = 13)
    prun eg.dtlessF $d/dtless_final.log $PYN $H/gr8j_dtless.py run $L --run=$d/run --worker=mmap --procs=$PROCS \
        --out=$d/dtless_final.json || fail dtlessF "exit"
    $PY $H/gr11_check.py dtless $d/dtless_final.json > $d/dtless_final.check.json || fail dtlessF "inconsistent, or a DT-less unknown undetermined"
    done_ dtlessF
fi
if want trifinal; then        # GR-11: every triangle equation of the final vector (pltri), the DT-less violations closed by their values
    BP=${EG_PLTRI_BUILD:-$d/build_pltri}
    if [ ! -x $BP/pltri ]; then
        GR8E_TARGETS=pltri bash $R/jobs/gr8e_build.sh B0 $BP > $d/build_pltri.log 2>&1 || fail trifinal "pltri build"
    fi
    : > $d/family_empty.bin
    run eg.trifinal $d/tri_final.log $BP/pltri l13 $d/plrun/export/final $d/plrun/ckpt/recs.seg $d/family_empty.bin $G3 \
        $d/tri_final --budget-gib=${EG_TRI_BUDGET:-280} || fail trifinal "pltri exit"
    run eg.trifinal_dtless $d/tri_final_dtless.log $PY $H/gr9_dtless.py --l13=$d/tri_final.json --gr8j=$d/dtless_final.json \
        --out=$d/tri_final_dtless.json || fail trifinal "gr9_dtless exit"
    $PY $H/gr11_check.py tri $d/tri_final.json $d/tri_final_dtless.json $d/dtless_final.json > $d/tri_final.check.json || fail trifinal "an open violation, or a site seeing a parameter"
    done_ trifinal
fi
if want famcheck; then        # GR-11: FV's place for the families -- every member's final value = x0 + s n
    : ${EG_FAMILY:?famcheck needs EG_FAMILY} ${EG_S:?famcheck needs EG_S}
    prun eg.famcheck $d/famcheck.log $PYN $H/gr11_fam.py check --family=$EG_FAMILY --run=$d/run --s=$EG_S --plrun=$d/plrun \
        ${EG_FAM_ROWS:+--expect-barrier-rows=$EG_FAM_ROWS} --out=$d/famcheck.json || fail famcheck "not PASS"
    done_ famcheck
fi
if want cleanrecs; then
    rm -f $d/plrun/ckpt/recs.seg $d/plrun/ckpt/graphs.seg
    done_ cleanrecs
fi
if want cloF; then
    closure eg.cloF $d/clo_final.log --run=$d/run --as-unknown=50 --out=$d/clo_final.json --inject-out=$d/inj_final.tsv \
        --emit-out=$d/emit_completed.tsv || fail cloF "exit"
    done_ cloF
fi
if want values && [ "${EG_VALUES:-0}" = 1 ]; then
    prun eg.values $d/values.log $PYN scripts/emit_vs_published.py --loop=$L --procs=$PROCS --emit=$d/emit_completed.tsv \
        ${EG_VALUES_EXPECT:+--expect-differ=$EG_VALUES_EXPECT} --out=$d/values.json || fail values "exit"
    done_ values
fi
if [ "$NFREE" -gt 0 ]; then
    if want fv; then
        closure eg.fv $d/recheck.log --run=$d/run --as-unknown=50 --recheck=$d/clo_S.json --out=$d/recheck.json \
            || fail fv "the FV closure exited nonzero (a control or the system failed)"
        $PY $H/gr8b_check.py fv $d/recheck.log --expect=PASS > $d/fv.check.json || fail fv "FV is not PASS"
        done_ fv
    fi
    if want nf1; then
        closure eg.nf1 $d/nf1.log --run=$d/run --as-unknown=50 --recheck=$d/clo_S_swapped.json --out=$d/nf1.json
        $PY $H/gr8b_check.py fv $d/nf1.log --expect=REFUSED > $d/nf1.check.json || fail nf1 "NF-1 is not REFUSED"
        done_ nf1
    fi
    if want nf2e; then
        rm -rf $d/run_nf2e
        run eg.nf2e_swap $d/nf2e_swap.log $PY $H/gr8b_adapt.py swap $d/run $d/clo_S.json $d/run_nf2e $d/clo_S_nf2e.json \
            --plrun=$d/plrun || fail nf2e "swap"
        closure eg.nf2e $d/nf2e.log --run=$d/run_nf2e --as-unknown=50 --recheck=$d/clo_S_nf2e.json --out=$d/nf2e.json
        $PY $H/gr8b_check.py fv $d/nf2e.log --expect=MISMATCH > $d/nf2e.check.json || fail nf2e "NF-2 (emulated) is not MISMATCH"
        rm -rf $d/run_nf2e
        done_ nf2e
    fi
    if want nf2 && [ "${EG_NF2_REAL:-0}" = 1 ]; then
        run eg.nf2_late $d/nf2.resume.log $PLRUN $d/plrun_swap --resume --late-inject=$d/late_swapped.bin --export $EG_ARGS
        prun eg.nf2_cert $d/nf2_cert.log $PY $H/gr8b_cert.py $d/plrun_swap --procs=$PROCS --out=$d/nf2_cert.json
        rm -f $d/plrun_swap/ckpt/opened.seg $d/plrun_swap/ckpt/records.seg $d/plrun_swap/ckpt/ckpt.bin
        rm -rf $d/run_swap
        prun eg.nf2_adapt $d/nf2_adapt.log $PYN $H/gr8b_adapt.py run $d/plrun_swap/export/final $d/run_swap \
            --certified=$d/nf2_cert.json --input=$INPUT --procs=$PROCS
        closure eg.nf2 $d/nf2.log --run=$d/run_swap --as-unknown=50 --recheck=$d/clo_S_swapped_nf2.json --out=$d/nf2.json
        $PY $H/gr8b_check.py fv $d/nf2.log --expect=MISMATCH > $d/nf2.check.json || fail nf2 "NF-2 is not MISMATCH"
        rm -rf $d/plrun_swap $d/run_swap
        done_ nf2
    fi
fi
echo "## end-game L = $L done $(date -Is)"
