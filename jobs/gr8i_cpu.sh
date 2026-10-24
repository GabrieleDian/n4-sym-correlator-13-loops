#!/bin/bash
# gpu_rewrite GR-8i, the CPU gate (GR8I_PREREG.md): the elimination by components and the resume across builds.
#   G8i-a  ctest; GR-3's shas at L = 8..11 (the new build)
#   G8i-b  test_elim 20000 1 and its three mutants (also in ctest), their output kept
#   G8i-c  plelim hide on the L = 11 run, k in {50, 200, 1000, 3000} x seeds {1, 2, 3}, --ref
#   G8i-d  plelim ckpt on the L = 13 run's checkpoint after det13, read-only (its listing before / after)
#   G8i-e  the old build (75af4b1c, from GR8I_OLD_WT) to the stop after S at L = 11; the new build's resume refused
#          without the flag, with another sha, on a checkpoint forged to name a build outside the list (every file
#          unchanged); then resumed with --resume-build=75af4b1c... to RUN END
#   G8i-e2 the chain across builds at L = 11: link A from the old worktree with the old build, link B from this one with
#          the new build and --resume-build in GR8C_ARGS (the dry run's stages, with values)
#   G8i-f  git diff 75af4b1c..HEAD -- native/: the files touched
# A record of the gate as run: G8i-e, G8i-e2 and G8i-f need the build before GR-8i, revision 75af4b1c of the
# development repository (GR8I_OLD_WT), which this repository does not contain. G8i-a to G8i-d need only this one.
# Steps go to $O/steps.jsonl (harness/gr8i_check.py). Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink),
# with GR8I_OLD_WT=<a worktree frozen at 75af4b1c, with its data/ symlink>.
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --job-name=gr8i_cpu
#SBATCH --constraint=9554|9534
#SBATCH --output=logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
R=$(pwd)
source jobs/l13_build_env.sh       # (OMP 256 spread; PATH: the env's ctest / python)
E=${N4_CONDA_ENVS:?set N4_CONDA_ENVS to the conda envs directory}/gpu-feasibility
PY=$E/bin/python
S=${N4_WORK:-$PWD/work}
O=${GR8I_OUT:-$S/gr8i}
OLD=${GR8I_OLD_WT:?}
OLDSHA=75af4b1c081f992660626f1b3228150b721abd50
L13=${N4_L13_RUN:-${N4_WORK:-$PWD/work}/l13}/plrun
H=$R/harness
EXP=$R/reference/gr8c/expected_gr8c.json
echo "# gr8i gate | host $(hostname) | $(lscpu | grep 'Model name' | sed 's/  */ /g') | commit $(git rev-parse HEAD) | old $(git -C $OLD rev-parse HEAD) | $(date -Is)"
git status --porcelain --untracked-files=no | head -5
sha256sum $EXP
rm -rf $O; mkdir -p $O/in $O/hide $O/l13 $O/xb
: > $O/steps.jsonl
st() { printf '{"step": "%s", "exit": %s, "log": "%s", "dir": "%s"}\n' "$1" $2 "$3" "$4" >> $O/steps.jsonl; echo "  [$1] exit $2 | $(date +%T)"; }
fsum() { (cd $1 && find . -type f \( -path './ckpt/*' -o -name 'records.bin' -o -name 'emit.bin' \) ! -name plrun.lock -print0 | sort -z | xargs -0 sha256sum); }

echo "## builds $(date -Is)"
l13_build $O/build_new > $O/build_new.log 2>&1 || { tail -20 $O/build_new.log; exit 1; }
(cd $O/build_new && ctest 2>&1 | tee $O/ctest.log | grep -E 'tests passed|tests failed|\*\*\*Failed')
(cd $OLD && GR8E_TARGETS=plrun bash jobs/gr8e_build.sh B0 $O/build_old) > $O/build_old.log 2>&1 \
    || { tail -20 $O/build_old.log; exit 1; }
for L in 8 9 10 11; do $PY $H/gr3b_prep.py nzprev $L $O/in/nzprev_L$L.bin > /dev/null; done
plr() { local name=$1 L=$2 d=$3 b=$4; shift 4
        env PL_NZPREV=$O/in/nzprev_L$L.bin $b/plrun $S/g3/L$L $L $d "$@" > $O/$name.log 2>&1; st $name $? $O/$name.log $d; }
NEW=$O/build_new; OLDB=$O/build_old

echo "## G8i-a: GR-3's shas at L = 8..11 $(date -Is)"
for L in 8 9 10 11; do plr L$L $L $O/L$L $NEW; done

echo "## G8i-b: the synthetic systems and the mutants $(date -Is)"
for v in "" _order _fastall _nodetall; do
    $NEW/tests/test_elim$v 20000 1 > $O/test_elim$v.out 2>&1; st test_elim$v $? $O/test_elim$v.out ""
done

echo "## G8i-c: hidden values at L = 11 $(date -Is)"
for k in 50 200 1000 3000; do for s in 1 2 3; do
    $NEW/plelim hide $O/L11 $k $s $O/hide/L11_k${k}_s$s --ref > $O/hide/L11_k${k}_s$s.log 2>&1
    st hide_k${k}_s$s $? $O/hide/L11_k${k}_s$s.log $O/hide
done; done

echo "## G8i-d: the L = 13 system off line (read-only) $(date -Is)"
ls -l --time-style=+%s.%N $L13 $L13/ckpt > $O/l13/listing_before.txt
/usr/bin/time -v $NEW/plelim ckpt $L13 $O/l13/elim > $O/l13/plelim.log 2>&1; st l13 $? $O/l13/plelim.log $O/l13
ls -l --time-style=+%s.%N $L13 $L13/ckpt > $O/l13/listing_after.txt

echo "## G8i-e: the resume across builds (L = 11) $(date -Is)"
plr xb_old 11 $O/xb/run $OLDB --stop-after=S
fsum $O/xb/run > $O/xb/fsum0
plr xb_noflag 11 $O/xb/run $NEW --resume
fsum $O/xb/run > $O/xb/fsum1
plr xb_other 11 $O/xb/run $NEW --resume --resume-build=e4623f62d0e3a7f2c5e1b9d8a6f4c3b2a1908070
fsum $O/xb/run > $O/xb/fsum2
cp -a $O/xb/run $O/xb/forged
FORGED=deadbeefdeadbeefdeadbeefdeadbeefdeadbeef
$PY -I -c "
import hashlib, sys
p = sys.argv[1]; b = bytearray(open(p, 'rb').read())
n = sys.argv[2].encode(); b[32:96] = n + b'\0' * (64 - len(n))      # CkptHead.build
b[-16:] = hashlib.blake2b(bytes(b[:-16]), digest_size=16).digest()  # the trailer
open(p, 'wb').write(b)" $O/xb/forged/ckpt/ckpt.bin $FORGED
fsum $O/xb/forged > $O/xb/fsum_f0
plr xb_forged 11 $O/xb/forged $NEW --resume --resume-build=$FORGED
fsum $O/xb/forged > $O/xb/fsum_f1
plr xb_resume 11 $O/xb/run $NEW --resume --resume-build=$OLDSHA

echo "## G8i-e2: the chain across builds (L = 11) $(date -Is)"
D=$O/chain
D0=$($PY -c "import json; d=json.load(open('$EXP'))['dry_run']['d0']; print(f\"{d['records']}:{d['new_graphs']}\")")
(cd $OLD && env GR8C_LINK=A GR8C_L=11 GR8C_D=$D GR8C_G3=$D/in/g3none_L11 GR8C_BUILD=$OLDB GR8C_REFRUN=$O/L11 GR8C_D0=$D0 \
    GR8C_BOUND=631 GR8C_MON_S=10 bash jobs/gr8c_chain.sh) > $O/chainA.out 2>&1
st chainA $? $O/chainA.out $D
ARGS="--chunk-budget=8GiB --test-passes=auto --test-budget=64G --open-spill=256MiB --solve-stream=16777216 --req-spill=4194304 --consume-stream --resume-build=$OLDSHA"
(cd $R && env GR8C_LINK=B GR8C_L=11 GR8C_D=$D GR8C_G3=$D/in/g3none_L11 GR8C_BUILD=$NEW "GR8C_ARGS=$ARGS" GR8C_MON_S=10 \
    EG_STOP_CONTROLS=50 EG_INPUT=auto EG_VALUES=1 \
    "GR8C_STAGES=resumeS adaptS cloS injectS nffiles cleanS late cert cleanck adaptF cleanrecs cloF values fv nf1 nf2e" \
    bash jobs/gr8c_chain.sh) > $O/chainB.out 2>&1
st chainB $? $O/chainB.out $D
[ -e $D/chain.lock ] && echo true > $O/end.chain_lock || echo false > $O/end.chain_lock
[ -e $D/plrun/ckpt/plrun.lock ] && echo true > $O/end.plrun_lock || echo false > $O/end.plrun_lock

echo "## G8i-f: the source diff $(date -Is)"
git diff --stat $OLDSHA HEAD -- native/ > $O/diffstat.txt
git diff --name-only $OLDSHA HEAD -- native/ > $O/diffnames.txt
cat $O/diffstat.txt

echo "## judge $(date -Is)"
$PY $H/gr8i_check.py judge --dir=$O --out=$O/verdict.json; J=$?
rm -rf $O/xb/forged/ckpt/*.seg $D/plrun/ckpt/*.seg $O/L*/ckpt/*.seg $O/xb/run/ckpt/*.seg
du -sh $O
echo "## done $(date -Is) | judge exit $J"
exit $J
