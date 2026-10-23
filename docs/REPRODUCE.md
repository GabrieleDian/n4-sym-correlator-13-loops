# Reproducing the paper

The commands below are the ones the paper's runs used, in this repository's layout. They run from the repository root,
with the Python environment active and these variables set:

    export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0      # production's canonical digests; reproducible order
    export N4_WORK=<scratch directory>                         # inputs and outputs (default: work/)
    export N4_L13_RUN=<directory of the 13-loop run>           # ~0.7 TB at its peak (default: $N4_WORK/l13)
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
   memory to decode. Decoded this way, every loop, 1 to 12, is row for row identical to the input of the computation.
2. **The packed loops** that the Python pipeline reads:

       python scripts/packed_input.py build <L>; python scripts/packed_input.py build-index <L>       # L = 6..11
       python scripts/packed_input.py filter-nonzero <L>                                              # L = 7..11

3. **The released coefficients**, loops 1–13 (appendix A), for step 0.4 and sections 6 and 8 below:

       bash scripts/fetch_release.sh                              # -> data/release/f_graphs/, checked against SHA256SUMS

   `bash scripts/fetch_release.sh data/release 12` downloads loop 12 only (314 MB).
4. **The twelve-loop input of the 13-loop run**: the nonzero loop-12 graphs of the published file, carrying the
   released twelve-loop coefficients, which differ from the published ones only in the corrected 25/8 (paper §7):

       python scripts/packed_input.py build-nonzero 12 --values=data/release/f_graphs/f_graph_12.parquet \
           --expect-differ=1a4288ab6ca6491056e7cfa7bee30870

   The builder digests each released row, refuses any difference from the published values other than the listed
   one, and re-reads the result against the published file and the released values. It writes `data/packed_loops_nz/loop_12.{pkl0,idx}`, byte for
   byte the input of the 13-loop run (`reference/nz/loop_12.sha256`). One node, about 10 GB
   (`jobs/maxwell/l13_nz_build12.sh`, which runs these checks).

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
(`--shards=16 --shard-launcher=srun --shard-nodes=4 --shard-cpus=8 --shard-threads-per-core=1 --reclaim`, 37 minutes). `jobs/maxwell/c4_triangle_closure.sh` and
`c4_values.sh` run the last three steps against `reference/c4/`.

**The native engine agrees graph by graph:**

    $B/plrun $S/g3/L<L> <L> $S/gr3/L<L>
    python $H/gr3_check.py <L> --out=$S/gr3/L<L>          # PASS: production's counts and the certified vector

- **Cost:** L = 8, 9, 10 take 0.4 s, 3 s and 35 s on one node.
- **As a test:** `pytest -m slow tests/test_native_gate.py` runs the whole chain at L = 8, from the graph records to the
  checks, in a temporary directory; and checks `pltri`'s terms of the violated triangle equations against the
  pre-images generated from each image (step 5).
- **The adapter, the closure, the census and the comparison with the published data at L = 8–11:**
  `jobs/gr4_cpu.sh`.

## 2. The twelve-loop correlator from eleven loops (paper §4 and §7)

`jobs/gr8b_cpu.sh`, in about 1.6 hours on one node:

1. `plrun` stops after its solve;
2. the triangle closure fixes the graphs without a double triangle;
3. `plrun` resumes with their values;
4. the exact certification runs (`$H/gr8b_cert.py`);
5. the final closure, census and comparison with the published data follow (`scripts/triangle_closure.py`,
   `scripts/nonzero_digest_census.py`, `scripts/emit_vs_published.py`).

The comparison reports exactly one difference: the coefficient of row 6, 25/8 against the published 57/8.

## 3. The thirteen-loop correlator (paper §4)

The chain is `jobs/gr8c_chain.sh`, whose end-game stages are in `jobs/gr8b_endgame.sh`. `ARGS` is the launch line:

    ARGS="--chunk-budget=8GiB --test-passes=auto --test-budget=64G --open-spill=256MiB --solve-stream=16777216 \
          --req-spill=4194304 --consume-stream"

| step | command | as run |
|---|---|---|
| build the input | `python $H/gr8b_prep.py g3none 13 $D/in/g3none_L13` | |
| rung-rule pre-images and the first fibres | `PL_NZPREV=$D/in/g3none_L13/nzprev.bin $B/plrun $D/in/g3none_L13 13 $D/plrun --stop-after=1 $ARGS` | 23.9 h |
| sweeps, determination, exact solution by components | `$B/plrun $D/in/g3none_L13 13 $D/plrun --resume --stop-after=S $ARGS` | 9.7 h; stops with 1,238,225 undetermined |
| the adapted run | `python $H/gr8b_adapt.py run $D/plrun/export/S $D/run --input=nonzero` | 39 min |
| **the two families** (before the next step: it reads the checkpoint) | `python $H/gr8k_target.py family --plrun=$D/plrun --run=$D/run --out=$S/gr8k/family` | |
| inject the family values | `python $H/gr11_fam.py inject --family=$S/gr8k/family.npz --run=$D/run --s=-1/2,-7/4 --out-dir=$D` | 4.1 h |
| final sweep, audit, outputs | `$B/plrun $D/in/g3none_L13 13 $D/plrun --resume --late-inject=$D/late.bin --export $ARGS` | 28 h, of which 27.2 h is the audit |
| exact certification of all 3,079,612,746 equations | `python $H/gr8b_cert.py $D/plrun --out=$D/cert.json` | 1 h |
| the certified run | `python $H/gr8b_adapt.py run $D/plrun/export/final $D/run --certified=$D/cert.json --input=nonzero` | |
| the graphs without a double triangle | `python $H/gr8j_dtless.py run 13 --run=$D/run --worker=mmap --out=$D/dtless_final.json` | 3.4 h |
| every triangle equation | `$B/pltri l13 $D/plrun/export/final $D/plrun/ckpt/recs.seg <empty family file> $D/in/g3none_L13 $D/tri_final` | 41 min |
| the families' values in the run | `python $H/gr11_fam.py check --family=… --run=$D/run --s=-1/2,-7/4 --plrun=$D/plrun` | |
| the verdict | `python $H/gr11_check.py l13` | |

**The family values.** The values s = −1/2 and −7/4 come from step 4 below. They are given in the gauge of
`family.npz`: x₀ has its first free parameter at 0, and the kernel vector is 1 there.

## 4. The free families and the local 14 → 13 equations (paper §5)

- **The undetermined system and its two families** (§5.1: the unknowns, the equations, the three components, the pair
  equations and their bipartite graph). Stop the run once more before the exact solution by components, after its
  last determination round (barrier 24 in the paper's run), cache the rows of the system, and read them:

      $B/plrun $D/in/g3none_L13 13 $D/plrun --resume --stop-after=24 $ARGS
      python reference/gr8i/ref/exact_solve2.py $D/plrun $S/elim      # rows.npz, and the exact solution
      python $H/family_structure.py $S/elim/rows.npz                    # about 1 minute, 7 GB

  The run then resumes with `--stop-after=S` as in step 3.
- **The elimination by components:** inside `plrun`; it can be checked off line with `$B/plelim` and
  `$H/gr8i_check.py`.
- **The triangle rule on every site of the families:**
  `python $H/gr8l_full.py run 13 --run=$D/run --family=$S/gr8k/family.npz …` (`jobs/gr8l_full.sh`).
  Also `pltri l13 … family.bin`, with the family file written by `python $H/gr9_prep.py family …`
  (`jobs/gr9_cpu.sh`, checks G9-d/e).
- **The local 14 → 13 cusp equations:**
  - the control at 9 and 10 loops:

        python $H/gr10_cusp14.py control 9 --seeds=20 --rounds=2
        python $H/gr10_cusp14.py control 10 --seeds=20 --rounds=2

  - the families:

        python $H/gr10_cusp14.py l13 --D=$D --family=$S/gr9/e/family.bin --gr8j=reference/gr8j/L13.json --rounds=3 …

    (`jobs/gr10_cusp14.sh`; about 2.5 h on one node).
  - the direct relations and the second neighbourhood: `jobs/gr10b.sh`, `jobs/gr10b_b.sh`.
- **The light-like limit of the family directions:** computed in the companion repository, not here.

## 5. The corrected twelve-loop coefficient (paper §7)

`pltri` evaluates every triangle equation of the twelve-loop data, 77,060,875 of them (`jobs/gr9_cpu.sh`, check
G9-c). `$S/g3/L12` holds the corrected value 25/8 (step 0.4), and no equation is violated. With the published 57/8
restored, exactly one is, the equation of row 6. `--terms` lists its terms:

    python $H/gr9_ref.py published 12 6 0 > published.json            # the published value of row 6: 57/8
    $B/pltri pub $S/g3/L12 L12_base                                   # 25/8: no violated equation
    $B/pltri pub $S/g3/L12 L12_pub --override=1a4288ab6ca6491056e7cfa7bee30870:57/8 --terms   # 57/8: exactly one
    python scripts/paper_row6.py --pltri=L12_pub.json --out=row6.json

- **Cost:** `pltri` 2.4 minutes on one node (128 threads, 28 GB); `paper_row6.py` 40 s.
- **Output:** `paper_row6.py` finds each term's row and numerator in the published data and checks it against the
  published row. It then prints table tab:row6 of appendix A: the 17 twelve-loop and 2 eleven-loop terms, the two
  weighted sums (c − 89/8 and −8), the value the equation fixes (25/8) and the residual with the published 57/8 (4).
- **An independent route:** with `--pull` the terms are generated from the image itself, by inverting the two shrinks
  (`bootstrap_rules.unshrink`). That enumerates the whole fibre of the image in Python: hours on one core at twelve
  loops.
- **As a test:** `tests/test_native_gate.py` checks the two routes against each other at eight loops.

## 6. The fishnets (paper §8, appendix B)

`F13` is the 13-loop file: the released one (step 0.3), or the authors' three columns as written by step 7's
`gr12_export.py export`; both give the same output. `F` collects the outputs.

    F13=data/release/f_graphs/f_graph_13.parquet; F=$S/fishnets; mkdir -p $F
    bash scripts/fetch_external.sh                               # the authors' figures
    python scripts/fishnet_threading.py enumerate --max-loop=13 --out=$F/fishnets13.json      # 124 multisets, 30 f-graphs
    python scripts/fishnet_threading.py check --in=$F/fishnets13.json --out=$F/fishnets13_check.json --l13=$F13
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
        --published=$F/published_values_check.json --out=$F/fishnet_certificate.json   # = paper/anc/fishnet_certificate.json
    pytest tests/test_fishnet_threading.py

The three digests are the planar images of the certificate, whose right-hand sides are published twelve-loop values;
`fishnet_published_check.py` reads them from the authors' file by their own Dial and numerator.

## 7. The 13-loop file and the released dataset (appendix A)

    python $H/gr12_export.py export --L=13 --source=run:$D/run,dtless:$D/dtless_final.json --out=f_graph_13.parquet
    python $H/gr12_export.py verify --file=f_graph_13.parquet --L=13 --truth=run:$D/run --family=$S/gr8k/family.npz \
        --s=-1/2,-7/4 --expect-dtless=0772ad1e:3/4,27554eb4:4,b5bb9e6f:-15/4 --expect-hist=$H/gr12_l13_tally.txt
    python release/flatten.py flatten --src=f_graph_13.parquet --L=13 --out=<release dir>   # release/build.sh

## 8. The statistics of the coefficients (paper §6)

    python scripts/paper_tables.py --release=data/release/f_graphs --out=stats.json      # about 20 minutes

It prints tables tab:counts and tab:values and the numbers of section 6's text, from the released files; the column of
all f-graphs, zeros included, comes from the published data (step 0.1).
