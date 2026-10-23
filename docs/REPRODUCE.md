# Reproducing the paper

The commands below are the ones the paper's runs used, in this repository's layout. They run from the repository root,
with the Python environment active and these variables set:

    export BOOTSTRAP_RULES_ENGINE=nauty PYTHONHASHSEED=0      # production's canonical digests; reproducible order
    export N4_WORK=<scratch directory>                         # inputs and outputs (default: work/)
    export N4_L13_RUN=<directory of the 13-loop run>           # ~0.7 TB at its peak (default: $N4_WORK/l13)
    B=build/cpu                                                # the native build (README)
    H=harness; S=$N4_WORK; D=$N4_L13_RUN

The SLURM scripts in `jobs/` chain these steps exactly as they were run on DESY's Maxwell cluster; read them for the
resource requests, the checkpoints and the judges' arguments.

**Costs:**
- The 13-loop computation needs one node with at least 768 GB of memory, 0.73 TB of disk, and about 72 hours on
  128 cores.
- Everything else runs in minutes to a few hours.

## 0. Inputs

1. **The published data**, loops 1–12, with all f-graphs including zeros:

       bash scripts/fetch_published.sh

   This writes `data/f_graphs/f_graph_<L>.parquet`. It needs Mathematica, and a machine with plenty of memory for
   loop 12. Decoded this way, every loop is row for row identical to the input of the computation.
2. **The packed loops** that the Python pipeline reads:

       python scripts/packed_input.py build <L>; python scripts/packed_input.py build-index <L>       # L = 6..11
       python scripts/packed_input.py filter-nonzero <L>                                              # L = 7..11

3. **The twelve-loop input of the 13-loop run**, the nonzero sector with the corrected coefficient 25/8 (paper §7):

       python scripts/packed_input.py build-nonzero 12 --values=<values TSV> \
           --expect-differ=1a4288ab6ca6491056e7cfa7bee30870

   The values TSV lists the published nonzero values with the one override (`jobs/maxwell/l13_nz_build12.sh`).
4. **`plrun`'s input directories:**

       python $H/probes/g1_extract.py <L> --out=$S/g1            # the graph records, L = 5..12
       python $H/probes/g3/g3_prep.py <L> --out=$S/g3/L<L>        # L = 8..11
       python $H/gr7_prep.py $S/g3/L12                            # L = 12
       python $H/gr8b_prep.py g3none 13 $D/in/g3none_L13          # L = 13

## 1. Checks at 8–11 loops (paper §4, "Lower loops")

    $B/plrun $S/g3/L<L> <L> $S/gr3/L<L>
    python $H/gr3_check.py <L> --out=$S/gr3/L<L>          # PASS: production's counts and the certified vector

- **Cost:** L = 8, 9, 10 take 0.4 s, 3 s and 35 s on one node.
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

`jobs/gr9_cpu.sh`, check G9-c:

    python $H/gr9_ref.py published 12 6 0 > published.json
    $B/pltri pub $S/g3/L12 L12_base                                   # 25/8: no violated equation
    $B/pltri pub $S/g3/L12 L12_pub --override=1a4288ab6ca6491056e7cfa7bee30870:57/8   # 57/8: exactly one

## 6. The fishnets (paper §8, appendix B)

    bash scripts/fetch_external.sh                               # the authors' figures
    python scripts/fishnet_threading.py enumerate --max-loop=13 --out=fishnets13.json        # 124 multisets, 30 f-graphs
    python scripts/fishnet_threading.py check --in=fishnets13.json --out=fishnets13_check.json --l13=<f_graph_13.parquet>
    python scripts/fishnet_local_system.py --seeds=reference/fishnets/seeds_GAB.json --layers=1 --certificate=1 \
        --l13=<f_graph_13.parquet> --out=local_system_GAB.json   # c(G), c(A), c(B) from loop 12 alone
    python scripts/fishnet_certificate_check.py --seeds=reference/fishnets/seeds_GAB.json --report=local_system_GAB.json \
        --layers=1 --out=certificate_check.json                  # the 15 equations by a second generator
    pytest tests/test_fishnet_threading.py

## 7. The 13-loop file and the released dataset (appendix A)

    python $H/gr12_export.py export --L=13 --source=run:$D/run,dtless:$D/dtless_final.json --out=f_graph_13.parquet
    python $H/gr12_export.py verify --file=f_graph_13.parquet --L=13 --truth=run:$D/run --family=$S/gr8k/family.npz \
        --s=-1/2,-7/4 --expect-dtless=0772ad1e:3/4,27554eb4:4,b5bb9e6f:-15/4 --expect-hist=$H/gr12_l13_tally.txt
    python release/flatten.py flatten --src=f_graph_13.parquet --L=13 --out=<release dir>   # release/build.sh

## Known gaps

These are steps without a committed script; the numbers in the paper were assembled from the outputs above:
- the statistics tables (§6), from the release files;
- the table of row 6's triangle equation (appendix A);
- the statistics of the large family's pair equations (§5);
- `reference/fishnets/seeds_GAB.json`, the graphs G, A and B, copied from the output of `fishnet_threading.py local`;
- the ancillary file `paper/anc/fishnet_certificate.json`, from `certificate_check.json`.
