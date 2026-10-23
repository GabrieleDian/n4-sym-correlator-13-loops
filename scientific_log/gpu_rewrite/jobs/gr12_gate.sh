#!/bin/bash
# gpu_rewrite GR-12, the gate (GR12_PREREG.md section 4.1): the tests; the writer at L = 8, 9, 10, 11 (twice) on the
# adapted runs on disk, each file verified against its run (A, A') and the published data (A, A', B); C's mutants at
# L = 10; G (L = 9 twice at two process counts); F on the L = 11 file. harness/gr12_check.py gate decides.
# Submit FROM A FROZEN WORKTREE, from its root (the data/ symlink).
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3&512G
#SBATCH --time=03:00:00
#SBATCH --job-name=gr12_gate
#SBATCH --output=/data/dust/user/gdian/gpu_scratch/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source scientific_log/gpu_rewrite/jobs/gr12_common.sh
O=${GR12_OUT:-$S/gr12/gate}
header "gr12 gate"
rm -rf $O; mkdir -p $O
: > $O/steps.jsonl

echo "## the tests $(date -Is)"
run tests $O/tests.log env BOOTSTRAP_RULES_ENGINE=nauty /data/dust/user/gdian/conda/envs/bootstrap-rules/bin/python \
    -m pytest -q -m "not slow" tests/test_fgraphs.py tests/test_nz_input.py tests/test_m5_spec_codec.py

leg() {   # leg <name> <L> <source> <truth-run>
    local n=$1 L=$2 src=$3 tru=$4 f=$O/$1/f_graph_$2.parquet
    mkdir -p $O/$n
    echo "## $n: L = $L from $src $(date -Is)"
    run $n.export $O/$n.export.log $X export --L=$L --source=$src --work=$O/work/$n --out=$f --procs=$PROCS \
        --report=$O/$n.export.json --label="gate leg $n"
    [ -n "$tru" ] && run $n.vA $O/$n.vA.log $X verify --file=$f --L=$L --truth=$tru --work=$O/work/$n.vA \
        --out=$O/$n.vA.json --procs=$PROCS
    run $n.vB $O/$n.vB.log $X verify --file=$f --L=$L --truth=pub:$L --published-B --work=$O/work/$n.vB \
        --out=$O/$n.vB.json --procs=$PROCS
}
R8=$S/gr11_dev/L8/run;          D8=$S/gr11_dev/L8/dtless_final.json
R9=$S/gr8c_folddev/run/run
R10=$S/gr8i_dev/chain10/run/run
R11a=$S/gr11_gate/eg/run;       D11=$S/gr11_gate/eg/dtless_final.json
R11b=$S/gr8i_fold/chain/run
leg L8 8 run:$R8,dtless:$D8 run:$R8,dtless:$D8
leg L9 9 run:$R9 run:$R9
leg L10 10 run:$R10 run:$R10
leg L11a 11 run:$R11a,dtless:$D11 run:$R11a,dtless:$D11
leg L11b 11 run:$R11b,dtless:$D11 run:$R11b,dtless:$D11

echo "## G: L = 9 again at another process count $(date -Is)"
mkdir -p $O/L9g
run L9g.export $O/L9g.export.log $X export --L=9 --source=run:$R9 --work=$O/work/L9g --out=$O/L9g/f_graph_9.parquet \
    --procs=$((PROCS / 2 - 1)) --report=$O/L9g.export.json --label="gate leg L9"

echo "## C: the mutants of the L = 10 file $(date -Is)"
mkdir -p $O/mut
for m in coef drop move swap mirror ext meta; do
    run mut_$m.make $O/mut_$m.make.log $X mutate --file=$O/L10/f_graph_10.parquet --kind=$m --out=$O/mut/$m.parquet
    run mut_$m.vB $O/mut_$m.vB.log $X verify --file=$O/mut/$m.parquet --L=10 --truth=pub:10 --published-B \
        --work=$O/work/mut_$m --out=$O/mut_$m.vB.json --procs=$PROCS
done

echo "## F: the paper's package on the L = 11 file (reported) $(date -Is)"
mma $O/L11a/f_graph_11.parquet

echo "## judge $(date -Is)"
$PY $H/gr12_check.py gate --dir=$O --out=$O/verdict.json
rm -rf $O/work
echo "## done $(date -Is)"
