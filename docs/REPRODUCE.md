# Reproducing the paper

The commands below are the ones the paper's runs used, in this repository's layout. They run from the repository root,
with the Python environment active and these variables set:

    export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0      # production's canonical digests; reproducible order
    export N4_WORK=<scratch directory>                         # inputs and outputs (default: work/)
    export N4_L13_RUN=<directory of the 13-loop run>           # ~0.7 TB at its peak (default: $N4_WORK/l13)
    export N4_CONDA_ENVS=<the conda envs directory>            # the jobs' environments by name (README "Data")
    export PL_DEPS=<dependency directory>                      # nauty, planarity, Boost (README); the jobs' builds read it
    B=build/cpu                                                # the native build (README)
    H=harness; S=$N4_WORK; D=$N4_L13_RUN

The SLURM scripts in `jobs/` chain these steps exactly as they were run on DESY's Maxwell cluster; read them for the
resource requests, the checkpoints and the judges' arguments. Submit them from the repository root, after
`mkdir -p logs`.

**Costs:**
- The 13-loop computation needs one node with at least 768 GB of memory, 0.73 TB of disk, and about 72 hours on
  128 cores.
- Everything else runs in minutes to a few hours.

## 0. Inputs

1. **The published data**, loops 1–12, with all f-graphs including zeros:

       bash scripts/fetch_published.sh

   This writes `data/f_graphs/f_graph_<L>.parquet`. It needs Mathematica; loop 12 takes about 11 minutes and 25 GB of
   memory to decode. Decoded this way, every loop, 1 to 12, is row for row identical to the input of the computation
   (`jobs/fetch_published_check.sh` compares loops 11 and 12 with a reference copy).
2. **The packed loops** that the Python pipeline reads:

       python scripts/packed_input.py build <L>; python scripts/packed_input.py build-index <L>       # L = 6..11
       python scripts/packed_input.py filter-nonzero <L>                                              # L = 7..11

3. **The released coefficients**, loops 1–13 (appendix A), for step 0.4 and sections 6, 8 and 10 below:

       bash scripts/fetch_release.sh                              # -> data/release/f_graphs/, checked against SHA256SUMS

   `bash scripts/fetch_release.sh data/release 12` downloads loop 12 only (314 MB).
4. **The twelve-loop input of the 13-loop run**: the nonzero loop-12 graphs of the published file, carrying the
   released twelve-loop coefficients, which differ from the published ones only in the corrected 25/8 (paper, appendix E):

       python scripts/packed_input.py build-nonzero 12 --values=data/release/f_graphs/f_graph_12.parquet \
           --expect-differ=1a4288ab6ca6491056e7cfa7bee30870

   The builder digests each released row, refuses any difference from the published values other than the listed
   one, and re-reads the result against the published file and the released values. It writes
   `data/packed_loops_nz/loop_12.{pkl0,idx}`, byte for byte the input of the 13-loop run
   (`reference/nz/loop_12.sha256`). It takes 3 h 51 min on one node, with 22 GB of memory.
   `jobs/maxwell/l13_nz_build12.sh` runs it with these checks (job 25402001: PASS). The job is Maxwell's: it takes a
   worktree checked out at a commit, with that commit in `<worktree>/.frozen_commit`, and reads the DUST quota.

5. **`plrun`'s input directories:**

       python $H/probes/g1_extract.py <L> --out=$S/g1            # the graph records, L = 5..12
       python $H/probes/g3/g3_prep.py <L> --out=$S/g3/L<L>        # L = 8..11
       python $H/gr7_prep.py $S/g3/L12                            # L = 12
       python $H/gr8b_prep.py g3none 13 $D/in/g3none_L13          # L = 13

## 1. Lower loops (paper §4, "Lower loops")

**The published coefficients satisfy every cusp, triangle and rung equation, 2 → 1 to 11 → 10** (the Python
implementation, which enumerates the ansatz and then generates and solves all equations):

    python scripts/gen_cusp_equations.py <L>          # L = 2..10: data/equations/cusp_<L>_<L-1>.parquet,
    python scripts/gen_triangle_equations.py <L>      #   each equation substituted with the published coefficients
    python scripts/gen_square_equations.py <L> --engine nauty --processes <p>          # the rung rule, L = 2..11
    python scripts/ooc_campaign.py <rule> 11 --spill-dir=<dir> --out-dir=data/equations/<rule>_11_10 \
        --engine nauty --processes 40                 # rule = cusp, triangle: 11 → 10, out of core
    python scripts/run_rederivation.py <L>            # L ≤ 10: loop L re-derived from loop L − 1 (anchored and joint)
    python scripts/rederive_ooc.py 11 --cusp data/equations/cusp_11_10 --triangle data/equations/triangle_11_10 --mode both

Each generator exits nonzero on any equation the published coefficients violate; the re-derivations report the
determined, undetermined and mismatched coefficients. L = 8 takes seconds; the jobs for 10 → 9 and 11 → 10 are
`jobs/maxwell/gen_{cusp,triangle}_10.sh`, `gen_square_11.sh`, `ooc_pair_dust.sh <rule> 11`, `rederive_{10,11}.sh`.

**The Python version of the method reproduces the published vectors at 8–11 loops** (the run, the triangle closure
of the DT-less graphs, the census, the comparison with the published values):

    export BOOTSTRAP_RULES_PACKED_INPUT=1 BOOTSTRAP_RULES_FLAT_KNOWN=1
    python scripts/owner_pipeline.py <L> --shards=4 --shard-procs=8 --procs=8 --shard-launcher=local \
        --shard-dir=$S/py/L<L> --emit=$S/py/emit_L<L>.tsv --post-s-sweep
    python scripts/triangle_closure.py <L> --run=$S/py/L<L> --as-unknown=50 --procs=8 --out=$S/py/tc_L<L>.json \
        --emit-out=$S/py/emit_L<L>_closed.tsv
    python scripts/nonzero_digest_census.py --loop=<L> --emit=$S/py/emit_L<L>_closed.tsv --positive-control
    python scripts/emit_vs_published.py --loop=<L> --emit=$S/py/emit_L<L>_closed.tsv      # differ 0, missing 0, extra 0

At L = 8 this takes half a minute on 8 cores, and the closure finds the one DT-less graph, `8161b284…` = −1; L = 10
takes 4 minutes on one node. L = 11 ran on five nodes, the coordinator on one and 16 shards on four
(`--shards=16 --shard-launcher=srun --shard-nodes=4 --shard-cpus=8 --shard-threads-per-core=1 --reclaim`, 37 minutes).

**The native engine agrees graph by graph:**

    $B/plrun $S/g3/L<L> <L> $S/gr3/L<L>
    python $H/gr3_check.py <L> --out=$S/gr3/L<L>          # PASS: production's counts and the certified vector

- **Cost:** L = 8, 9, 10 take 0.4 s, 3 s and 35 s on one node.
- **As a test:** `pytest -m slow tests/test_native_gate.py` runs the whole chain at L = 8, from the graph records to the
  checks, in a temporary directory; and checks `pltri`'s terms of the violated triangle equations against the
  pre-images generated from each image (step 5).
- **The adapter, the closure and the comparison with the published values at L = 8–11.** This is the end-game of
  sections 2 and 3, run on the dataset's input (the native environment active, `N4_CONDA_ENVS` set). L = 8 takes
  74 s on 8 cores: the closure finds `8161b284…` = −1, and 1,060 values are equal, none different:

      EG_L=<L> EG_G3=$S/g3/L<L> EG_OUT=$S/eg/L<L> EG_B=$B EG_INPUT=auto EG_STOP_CONTROLS=50 EG_VALUES=1 \
          bash jobs/gr8b_endgame.sh

## 2. The twelve-loop correlator from eleven loops (paper §4 and appendix E)

`jobs/l12_endgame.sh` runs `plrun` on `$S/g3/L12` (steps 0.4 and 0.5: the nonzero twelve-loop graphs, as an index
only), then the end-game of sections 1 and 3, then the comparison with the published values:

    sbatch --wait jobs/l12_endgame.sh                           # from a frozen worktree's root

1. `plrun` stops at the end of Phase S;
2. the adapter and the triangle closure (`scripts/triangle_closure.py --free-from`) value the graphs without a double
   triangle and the free pair;
3. `plrun` resumes with these values (`--late-inject`) and exports;
4. then come the exact certification (`$H/gr8b_cert.py`), the certified run, the final closure and FV's re-check with
   its controls;
5. last, `scripts/emit_vs_published.py --expect-differ=1a4288ab6ca6491056e7cfa7bee30870:25/8`. It passes only if the
   one difference is the coefficient of row 6, 25/8 against the published 57/8.

The job exits 0 only if every stage passes. It took 1 h 15 min on one node (two EPYC 9554, 77 GB), job 25405408:
- 35,503,734 values equal and the one expected difference, with none missing and none extra;
- FV's re-check PASS, NF-1 refused, NF-2 a mismatch.

The paper's figure, 94 minutes on one node, was measured with an earlier build of the same computation.

## 3. The thirteen-loop correlator (paper §4)

The run took one node with 768 GB. `G=$D/in/g3none_L13` is `plrun`'s input (step 0.5), and `ARGS` is the launch line:

    ARGS="--chunk-budget=8GiB --test-passes=auto --test-budget=64G --open-spill=256MiB --solve-stream=16777216 \
          --req-spill=4194304 --consume-stream"

**One build for every step.** Every step resumes the same checkpoint, and `plrun` refuses a checkpoint written by
another build. So build it once, on a node of the run's type, in `$D/build`, the directory the chain's jobs use:

    source jobs/l13_build_env.sh; l13_build $D/build

**The order.** The steps must run in this order (the jobs of section 4 take the same lock, so none of them overlaps a link):
- Step 2 stops where section 4 reads the undetermined system.
- Section 4's families need the state that steps 3 and 4 leave: the export after S, its checkpoint, and the adapted run
  `$D/run` with `adaptS` in `$D/stages.done`. The end-game of step 5 replaces that state.

**The jobs.** Steps 3–5 are links B of `jobs/gr8c_chain.sh`, one job each, under the run's chain lock. The script
sets no wall time, so each submission gives one (the cluster's default is an hour). Each runs the
stages of `jobs/gr8b_endgame.sh` that `GR8C_STAGES` names. `--wait` returns when the job ends, with its exit status.
`GR8C_B_WITHOUT_GO=1` is needed because steps 1 and 2 run `plrun` directly: link A would instead decide from a memory
projection. The settings common to the links:

    LB="GR8C_LINK=B,GR8C_L=13,GR8C_D=$D,GR8C_G3=$G,GR8C_B_WITHOUT_GO=1,EG_INPUT=nonzero,EG_STOP_CONTROLS=0,EG_NF2_REAL=0"

1. **The rung-rule pre-images and the first fibres** (23.9 h):

       PL_NZPREV=$G/nzprev.bin $D/build/plrun $G 13 $D/plrun --stop-after=1 $ARGS

2. **The determination rounds**, to the last one (barrier 24 in the paper's run). Here section 4 reads the system:

       PL_NZPREV=$G/nzprev.bin $D/build/plrun $G 13 $D/plrun --resume --stop-after=24 $ARGS

3. **The exact solution by components, to the end of Phase S** (9.7 h with step 2; it stops with 1,238,225
   undetermined). This is the stage `resumeS`, `plrun --resume --stop-after=S`:

       sbatch --wait --time=1-00:00:00 "--export=ALL,$LB,GR8C_STAGES=resumeS" jobs/gr8c_chain.sh

4. **The adapted run after S** (39 min). This is the stage `adaptS`,
   `gr8b_adapt.py run $D/plrun/export/S $D/run --input=nonzero`:

       sbatch --wait --time=04:00:00 "--export=ALL,$LB,GR8C_STAGES=adaptS" jobs/gr8c_chain.sh

   Then section 4 runs, before step 5: the families, and their values s = −1/2 and −7/4. They are given in the gauge
   of `family.npz`, where x₀ has its first free parameter at 0 and the kernel vector is 1 there.
5. **The end-game** (about 37 h). `EG_S` holds a comma, which `--export` would split, so it comes from the
   environment:

       EG_S=-1/2,-7/4 sbatch --wait --time=2-00:00:00 --signal=B:USR1@3600 \
         "--export=ALL,$LB,EG_FAMILY=$S/gr8k/family.npz,GR8C_STAGES=famS nfmut cleanS late cert cleanck adaptF dtlessF trifinal famcheck cleanrecs" \
         jobs/gr8c_chain.sh

   Its stages:

   | stage | what it does | as run |
   |---|---|---|
   | `famS` | the families' values into a late-injection file: `gr11_fam.py inject --family=… --run=$D/run --s=-1/2,-7/4 --out-dir=$D` | 4.1 h |
   | `nfmut` | a mutant of that file, refused by `plrun`'s dry run with nothing changed | |
   | `cleanS` | removes the adapted run after S and the S export's files | |
   | `late` | the final sweep, the audit and the outputs: `plrun … --resume --late-inject=$D/late.bin --export` | 28 h, of which 27.2 h is the audit |
   | `cert` | the exact certification of all 3,079,612,746 equations: `gr8b_cert.py $D/plrun --out=$D/cert.json` | 1 h |
   | `cleanck`, `adaptF` | the certified run: `gr8b_adapt.py run $D/plrun/export/final $D/run --certified=$D/cert.json --input=nonzero` | |
   | `dtlessF` | the graphs without a double triangle: `gr8j_dtless.py run 13 --run=$D/run --worker=mmap --out=$D/dtless_final.json`, then `gr11_check.py dtless` | 3.4 h |
   | `trifinal` | every triangle equation: `pltri l13` on the final export, with an empty family file, to `$D/tri_final`; then the DT-less equations closed by their values (`gr9_dtless.py --l13=$D/tri_final.json --gr8j=$D/dtless_final.json`) and `gr11_check.py tri` | 41 min |
   | `famcheck` | every family member's final value is x₀ + s·n: `gr11_fam.py check … --out=$D/famcheck.json` | |

6. **The verdict:**

       python $H/gr11_check.py l13 --dir=$D --out=$D/verdict_l13.json

   It reads the stages' outputs and logs in `$D`.

## 4. The free families and the local 14 → 13 equations (paper §5)

Each item below runs at the point of section 3 that it names. The jobs take `$D` from `N4_L13_RUN`.

- **The undetermined system and its two families** (§5.1: the unknowns, the equations, the three components, the pair
  equations and their bipartite graph). This runs at the stop of step 2, from its checkpoint:

      E=$S/l13_elim_probe; mkdir -p $E
      python reference/gr8i/ref/exact_solve2.py $D/plrun $E           # rows.npz, and the exact solution
      python reference/gr8i/ref/exact_solve3.py $D/plrun $E           # the system by component, the determined values
      python $H/family_structure.py $E/rows.npz                         # about 1 minute, 7 GB

- **The families** (`family.npz`) run after step 4. The job is `jobs/gr8k_target.sh` (its `plrun` is `$D/build`'s),
  whose L = 11 control comes first:

      mkdir -p $S/gr8k
      python $H/gr8k_target.py family --plrun=$D/plrun --run=$D/run --out=$S/gr8k/family

- **The elimination by components:** inside `plrun`. `$B/plelim` runs it off line on a checkpoint. The exact
  solution of the first item is its reference: `exact_solve3.py` gives the system by component, and
  `reference/gr8i/ref/exact_solve3.json` and `values.sha256` record the paper's run.
- **The triangle rule on every site of the families** runs after step 4, in two jobs:
  - `jobs/gr8l_full.sh`:

        mkdir -p $S/gr8l
        python $H/gr8l_full.py run 13 --run=$D/run --family=$S/gr8k/family.npz --gr8k=reference/gr8k/L13.json.gz \
            --table=$S/gr8l/L13_sites.tsv.gz --procs=128 --out=$S/gr8l/L13.json

  - natively, `jobs/gr9_cpu.sh` (checks G9-d and G9-e):

        mkdir -p $S/gr9/e
        python $H/gr9_prep.py family $S/gr8k/family.npz $D/plrun --out=$S/gr9/e/family.bin
        $B/pltri l13 $D/plrun/export/S $D/plrun/ckpt/recs.seg $S/gr9/e/family.bin $G $S/gr9/e/L13

- **The local 14 → 13 cusp equations** run after step 4 and the previous item. The job is `jobs/gr10_cusp14.sh`, about
  2.5 h on one node; `harness/gr10_check.py judge` decides.
  - The control at 9 and 10 loops, with a mutant at 9:

        mkdir -p $S/gr10
        python $H/gr10_cusp14.py control 9 --seeds=20 --rounds=2 --procs=128 --out=$S/gr10/c9
        python $H/gr10_cusp14.py control 10 --seeds=20 --rounds=2 --procs=128 --out=$S/gr10/c10

  - The families. `--family-sha` is the line `e/family.bin` of `reference/gr9/tables.sha256`:

        python $H/gr10_cusp14.py l13 --D=$D --family=$S/gr9/e/family.bin --family-sha=<sha256> \
            --gr8j=reference/gr8j/L13.json --rounds=3 --max-keys=200000000 --wall=72000 --procs=128 --out=$S/gr10/l13

  - The direct relations and the second neighbourhood: `jobs/gr10b.sh`, `jobs/gr10b_b.sh`
    (`harness/gr10b_check.py judge`).
- **The light-like limit of the family directions:** computed in the companion repository, not here (see "Not
  reproduced here" at the end).

## 5. The corrected twelve-loop coefficient (paper, appendix E)

`pltri` evaluates every triangle equation of the twelve-loop data, 77,060,875 of them (`jobs/gr9_cpu.sh`, check
G9-c). `$S/g3/L12` holds the corrected value 25/8 (step 0.4), and no equation is violated. With the published 57/8
restored, exactly one is, the equation of row 6. `--terms` lists its terms:

    python $H/gr9_ref.py published 12 6 0 > published.json            # the published value of row 6: 57/8
    $B/pltri pub $S/g3/L12 L12_base                                   # 25/8: no violated equation
    $B/pltri pub $S/g3/L12 L12_pub --override=1a4288ab6ca6491056e7cfa7bee30870:57/8 --terms   # 57/8: exactly one
    python scripts/paper_row6.py --pltri=L12_pub.json --out=row6.json

- **Cost:** `pltri` 2.4 minutes on one node (128 threads, 28 GB); `paper_row6.py` 40 s.
- **Output:** `paper_row6.py` finds each term's row and numerator in the published data and checks it against the
  published row. It then prints table tab:row6 of appendix E: the 17 twelve-loop and 2 eleven-loop terms, the two
  weighted sums (c − 89/8 and −8), the value the equation fixes (25/8) and the residual with the published 57/8 (4).
- **An independent route:** with `--pull` the terms are generated from the image itself, by inverting the two shrinks
  (`bootstrap_rules.unshrink`). That enumerates the whole fibre of the image in Python: hours on one core at twelve
  loops.
- **As a test:** `tests/test_native_gate.py` checks the two routes against each other at eight loops.

## 6. The fishnets (paper §7, appendix B)

`F13` is the 13-loop file: the released one (step 0.3), or the authors' three columns as written by step 7's
`gr12_export.py export`. Both give the same output, but `fishnet_local_system.py` takes 40 minutes on the released
file and 4 on the authors' columns (one dial per row). `F` collects the outputs.

    F13=data/release/f_graphs/f_graph_13.parquet; F=$S/fishnets; mkdir -p $F
    bash scripts/fetch_external.sh                               # the authors' figures
    python scripts/fishnet_threading.py enumerate --max-loop=13 --out=$F/fishnets13.json      # 124 multisets, 30 f-graphs
    python scripts/fishnet_threading.py check --in=$F/fishnets13.json --out=$F/fishnets13_check.json --l13=$F13 \
        --expect-disagree=60e77fd94508                           # exits 0 iff G is the one disagreement
    python scripts/fishnet_threading.py local --in=$F/fishnets13.json --digest=60e77fd94508 --l13=$F13 --out=$F/local_G.json
    python scripts/fishnet_paper_files.py seeds --fishnets=$F/fishnets13.json --local=$F/local_G.json \
        --out=$F/seeds_GAB.json                                  # = reference/fishnets/seeds_GAB.json
    python scripts/fishnet_local_system.py --seeds=$F/seeds_GAB.json --layers=1 --certificate=1 --l13=$F13 \
        --out=$F/local_system_GAB.json                           # c(G), c(A), c(B) from loop 12 alone
    python scripts/fishnet_certificate_check.py --seeds=$F/seeds_GAB.json --report=$F/local_system_GAB.json \
        --layers=1 --out=$F/certificate_check.json               # the 15 equations by a second generator
    python scripts/fishnet_published_check.py --out=$F/published_values_check.json \
        --digests=39a1b1e1bde70b4376d8a10f5c0b91f4,5e54a0b3e2c0ec2180ba2ceddf7dab6a,6437892c96a433c96306d2fbb62bb955
    python scripts/fishnet_paper_files.py ancillary --report=$F/local_system_GAB.json --check=$F/certificate_check.json \
        --published=$F/published_values_check.json --out=$F/fishnet_equations.json
    python scripts/fishnet_marks.py $F/fishnet_equations.json $F/fishnet_certificate.json   # = paper/anc/fishnet_certificate.json
    python scripts/fishnet_figures.py --evidence=$F --out=$F/figures   # = paper/figures/fig_exception.tex, fig_equation.tex
    pytest tests/test_fishnet_threading.py

The three digests are the planar images of the certificate, whose right-hand sides are published twelve-loop values;
`fishnet_published_check.py` reads them from the authors' file by their own Dial and numerator.
`fishnet_marks.py` adds the double triangle to be pinched in every member, the images and the orders of the symmetry
groups, after generating each fibre once more from its image (12 s on one node; `pytest -m slow
tests/test_fishnet_paper_files.py` repeats it). The paper's figure of the exception is `paper/figures/fig_exception_src.tex`,
the output of `fishnet_figures.py` with the labels o_0, …, o_5 and in the style of the paper; compile it with `pdflatex` and
crop the page.

## 7. The 13-loop file and the released dataset (appendix A)

These steps use the native environment (`environment-native.yml`). `harness/gr12_export.py` writes with pyarrow
25.0.0 and refuses any other version.

The 13-loop file comes first. It takes about 2 h, under the run's chain lock:

    sbatch --wait jobs/gr12_l13.sh

The job runs the export and its verification, below, then `harness/gr12_check.py l13`, which writes `$W/verdict.json`.
It exits nonzero if any of the three fails.

    W=$S/gr12/l13; mkdir -p $W/L13
    python $H/gr12_export.py export --L=13 --source=run:$D/run,dtless:$D/dtless_final.json --work=$W/work/L13 \
        --out=$W/L13/f_graph_13.parquet --procs=128 --report=$W/L13.export.json
    python $H/gr12_export.py verify --file=$W/L13/f_graph_13.parquet --L=13 --truth=run:$D/run,dtless:$D/dtless_final.json \
        --work=$W/work/L13.vA --out=$W/L13.vA.json --procs=128 --family=$S/gr8k/family.npz --s=-1/2,-7/4 \
        --expect-dtless=0772ad1e:3/4,27554eb4:4,b5bb9e6f:-15/4 --expect-hist=$H/gr12_l13_tally.txt --hist-plus=3/4,4,-15/4

`$W/L13/f_graph_13.parquet` is in the authors' three columns. The released dataset follows:

    sbatch --wait jobs/gr12_l12.sh     # loop 12: the published file's canonical export, verified
    bash release/export_1_11.sh        # loops 2-11: the same; and loop 12's export re-verified
    bash release/build.sh              # loops 1-13 in the release format, each source verified and checked
    python release/flatten.py same $S/n4ds/release/f_graphs/f_graph_13.parquet data/release/f_graphs/f_graph_13.parquet

`release/build.sh` refuses a source without a passing verification (the export scripts' and `jobs/gr12_l13.sh`'s
`verdict.json`). It keeps loop 1's published row (K₅ has no planar embedding) and applies the one correction at loop 12
(57/8 → 25/8). The rebuilt files hold the downloaded ones'
rows, which `flatten.py same` compares. Their sha256 differs from `SHA256SUMS` only through the footer, which records
where the sources were (`docs/DATA_FORMAT.md`; the released format itself is described in `release/dataset_card.md`).

**The anti-prism** (§6) has one checker:

    PYTHONPATH=src:scripts python $H/gr12_m42.py --file=$W/L13/f_graph_13.parquet --out=$S/m42.json

It exits 0 if and only if three things hold:
- exactly one f-graph carries −42;
- its rung image is the 16-point anti-prism C₁₆(1,2);
- the anti-prism has exactly one rung pre-image, that f-graph.

## 8. The statistics of the coefficients (paper §6)

    python scripts/paper_tables.py --release=data/release/f_graphs --out=stats.json      # about 20 minutes

It prints tables tab:counts and tab:values and the numbers in the text of section 6, from the released files. The
column of all f-graphs, zeros included, comes from the published data (step 0.1).

## 9. The fibre theorem against a direct enumeration (appendix D)

    python scripts/probe_split_equals_unpinch.py 8    # the fibre member by member
    python scripts/probe_k0_bound.py 8                # |fibre| <= C(N,k) and the singleton case

The argument is the loop of the pre-images; the images are one loop lower. Each script enumerates every cusp orbit
with a planar 3-connected host, and compares the theorem's split candidates with the fibre that `unpinch` generates
directly. It writes its report to `$N4_WORK` and exits nonzero on any mismatch or violation.
- **The paper's population:** every cusp of every seven-loop image, 14,460 of them, in about 4 minutes for each
  script. Every member is exact, no bound is violated, and every k = 0 cusp is a singleton whose member has the
  closed form.
- **As a test:** `tests/test_appendix_d_probes.py` runs both scripts on the six-loop images (1,108 cusps).

## 10. The anti-prism at eighteen points (paper §8)

    sbatch --wait jobs/ap_local.sh      # AP_RELEASE=<the released dataset>, default data/release

The job runs after the 13-loop run and takes its lock. It reads the packed loops 7 to 11 (step 0.2), the nonzero
loop 12 (step 0.4), the completed 13-loop vector and the released 13-loop file. Its parts are:
- **The controls** at 12, 14 and 16 points: `python $H/ap_local.py control <M> --mutate=auto --members=1 --out=<prefix>`
  for M = 6, 7, 8. The first step gives A_6 = −5, A_7 = 14 and A_8 = −42 and the other members of the anti-prism's equation from the
  published coefficients one loop below, all equal to the published ones, and changing one input coefficient
  makes the system inconsistent.
- **Eighteen points:** `python $H/ap_local.py l13 --D=$D --release=data/release --dtless=reference/gr11/l13/dtless_final.json
  --members=1 --out=<prefix>`. It exits 0 only if A_9 and the 42 members without a configuration of the rung rule are
  determined and no equation is violated. The first step determines all of them, and the second repeats it with more
  equations. A 13-loop graph that is not in the vector counts as zero, and all those looked
  up are listed in `<prefix>.absent.txt`.
- **What A_9 rests on:** `python $H/ap_inputs.py --D=$D --dtless=reference/gr11/l13/dtless_final.json --out=<file>`. Every
  use of the rung rule in the first step is checked to be a cusp equation with a single member of weight one. With all
  the 13-loop coefficients of the first step unknown, the equations leave one relation between A_9 and five of them. The elimination
  is over the rationals.
- **The numbers of the paper:** `python $H/ap_check.py <prefix>.json <file>` compares both outputs with A_9 = 132, the closed
  formula for all 494 members, and the counts of section 8 and appendix D.

`reference/ap18/` holds the results of the paper's run. The closed form of the members (`scripts/antiprism_system.py`) is
only compared with the results. The figures of the section are drawn from the member graphs:

    python scripts/antiprism_figures.py catalan.tex      # = paper/figures/catalan.tex

- **As a test:** `tests/test_antiprism_system.py` checks the closed form's equation, the factorisation of every coefficient
  up to 20 points, the generated fibre up to 22 points, the figures, and the control at 12 points.

## Not reproduced here

These parts of the paper are computed elsewhere, or follow from the computations above without code of their own:
- **The light-like limits** of §§5–7 and appendix E (the finite-field evaluations at 16 and 17 points, the Hamiltonian
  cycles of the nonzero f-graphs, and the light-like limit of the family directions). They are the companion paper's
  computations and code (`Dian:companion`).
- **The exhaustive `plantri` enumeration** of §6 (every planar 3-connected graph with minimum degree at least four on
  n ≤ 18 vertices is Hamiltonian). It was carried out for the companion paper.
- **The vanishing of f-graphs of connectivity < 3, derived from the cusp rule up to n = 14 points** (§4). This is
  section 1's re-derivation: at L ≤ 10, `run_rederivation.py`'s cusp-only mode determines every coefficient but those
  of the graphs without a double triangle, with no mismatch against the published data, where every f-graph of
  connectivity < 3 has coefficient 0.
- **The published data** themselves (arXiv:2503.15593), which step 0.1 downloads and decodes.
