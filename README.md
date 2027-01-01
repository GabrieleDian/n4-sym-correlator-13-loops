# n4-sym-correlator-13-loops

Code for the paper *The four-point correlator integrand of planar N=4 SYM at thirteen loops* (G. Dian,
[arXiv:2612.50423](https://arxiv.org/abs/2612.50423)). It
computes the 13-loop coefficients of the f-graph expansion of the four-point correlator of planar N=4 super Yang–Mills
from the 12-loop ones with the cusp (double-triangle) and triangle rules, and contains every check the paper reports.

The coefficients themselves (loops 1–13, one nonzero f-graph per row) are the dataset
[`Gabriele-dian/n4-sym-correlator-13-loops`](https://huggingface.co/datasets/Gabriele-dian/n4-sym-correlator-13-loops)
on Hugging Face.

## What is where

| directory | content |
|---|---|
| `src/bootstrap_rules/` | the Python package: f-graphs and their encoding, canonical forms (nauty), symmetry factors, the pinch and its inverse (fibres), the cusp, triangle and rung rules, exact solvers |
| `native/` | the C++ engine: `plrun` (the 13 → 12 computation: generation of the ansatz together with the cusp equations, exact solution, audit), `pltri` (every triangle equation of a vector), `plelim` (the exact elimination by connected components) |
| `scripts/` | the Python reference implementation of the same method (`pipeline_prototype.py`, `owner_pipeline.py`), the triangle closure that generates and fixes the graphs without a double triangle (`triangle_closure.py`), the packed inputs, the census and the comparison with the published data, the fishnet scripts, the fetching of public data |
| `harness/` | the stages around `plrun`: input preparation, the end-game (adapter, exact certification, family injection, DT-less closure, triangle check), the free families (the local 14 → 13 equations), the 13-loop export, and the judges of every check |
| `jobs/` | the SLURM job scripts as run on DESY's Maxwell cluster (`jobs/maxwell/`: the Python pipeline's jobs). They are the routes of `docs/REPRODUCE.md`; paths come from environment variables (below) |
| `reference/` | pinned inputs and expected values that the documented routes read, and summaries of the 13-loop run (e.g. the three DT-less values) |
| `release/` | the conversion to the released dataset and its card |
| `paper/` | the paper's ancillary file and figure sources |
| `tests/` | the test suite |

**Stage labels.** Comments, job names and the files in `reference/` name the stages of the computation as it was
developed (GR-9, G-3, C-4, B-9, M-8b, …) and often cite their notes in the development log
(`scientific_log/…`, `PREREG_*.md`). The log is not part of this repository; the labels identify the runs, and
`reference/` holds what the jobs and judges read.

## Install

Python (conda), two environments, as the computation used them:

    conda env create -f environment.yml        # the Python pipeline and the tests: Python 3.11, numpy, pyarrow 24.0.0,
    conda activate n4-sym-correlator           #   networkx, pynauty 2.8.8.1
    pip install -e ".[test,data]"

    conda env create -f environment-native.yml # the harness, the native build and the exports: pyarrow 25.0.0 (the
    conda activate n4-native                   #   writer of the released files), cmake, the Thrust headers
    pip install -e .

Native engine (Linux, GCC ≥ 11, CMake ≥ 3.18, OpenMP). It needs, in one directory `$DEPS`:
nauty 2.8.8 (`nauty-2.8.8/`, the version bundled by pynauty 2.8.8.1, so that the digests agree), Boost 1.86 headers
(`boost-1.86.0/include`) and planarity 4.0.1.0 (`planarity-4.0.1.0/`), plus the header-only Thrust/CUB library
(CCCL, e.g. from a CUDA toolkit, or `$CONDA_PREFIX/targets/x86_64-linux/include` in `environment-native.yml`; CUDA
itself is not needed for the CPU build):

    export PL_DEPS=$DEPS                       # the job scripts' own builds read it from the environment
    cmake -S native -B build/cpu -DPL_GPU=OFF -DPL_CUDA_INCLUDE=<dir containing thrust/> \
          -DCMAKE_BUILD_TYPE=Release "-DPL_MARCH=-march=native"
    cmake --build build/cpu -j
    (cd build/cpu && ctest)                    # needs the graph records of loops 9-11 in $N4_WORK/g1 (REPRODUCE.md 0.5)

Mathematica (any recent version) is needed only to decode the published data (below).

## Data

    bash scripts/fetch_published.sh [loops]    # the published data of arXiv:2503.15593, loops 1-12, all f-graphs
                                               # -> data/f_graphs/f_graph_<L>.parquet (decoded with Mathematica)
    bash scripts/fetch_external.sh             # arXiv:2503.15593's source: the authors' figures (fishnet tests)
    bash scripts/fetch_release.sh              # the released coefficients, loops 1-13 -> data/release/f_graphs/

Decoded from the published data, loops 1 to 12 are row for row identical to the input of the computation. Working files go to `$N4_WORK` (default
`work/`); the job scripts also use `N4_ROOT` (the repository), `N4_L13_RUN` (the 13-loop run directory) and
`N4_CONDA_ENVS`. As run, `N4_CONDA_ENVS` held two environments:
- `bootstrap-rules`, for the Python pipeline and the tests: `environment.yml`;
- `gpu-feasibility`, for the harness, the native build and the exports: `environment-native.yml`.

Create them under these names (`conda env create -f … -n <name>`), or edit the jobs' environment lines.

## Tests

    PYTHONHASHSEED=0 BOOTSTRAP_RULES_ENGINE=nauty pytest tests/ -q -m "not slow"     # ~4 min
    PYTHONHASHSEED=0 BOOTSTRAP_RULES_ENGINE=nauty pytest tests/test_native_gate.py -m slow   # plrun end to end, and pltri's terms, at 8 loops

Most tests read the published data (`data/f_graphs`, above). Without it they are skipped, and the reason is printed. The
fishnet tests also need `scripts/fetch_external.sh`. Those of the packed input files need moreover the packed
loops 7 and 8 (`docs/REPRODUCE.md`, step 0.2). From a fresh clone with `environment.yml`, the data and these two files, the
fast suite gives 1002 passed and 20 skipped: the skipped ones are the fishnet tests that read the authors' figures
(`scripts/fetch_external.sh`). Without the packed files 36 are skipped.

## Reproducing the paper

`docs/REPRODUCE.md` gives the commands for every result computed here, stage by stage, with the measured costs; its last
section lists what the paper takes from elsewhere (the light-like limits of the companion paper, [arXiv:2612.50415](https://arxiv.org/abs/2612.50415)). In short:

| result (paper section) | entry point | cost |
|---|---|---|
| the published coefficients satisfy the cusp, triangle and rung equations, 2 → 1 to 11 → 10 (§4) | `scripts/gen_{cusp,triangle,square}_equations.py`, `scripts/ooc_campaign.py`, `scripts/run_rederivation.py`, `scripts/rederive_ooc.py` | seconds to hours on one node |
| the Python version of the method at 8–11 loops (§4) | `scripts/owner_pipeline.py` + `scripts/triangle_closure.py` + `scripts/emit_vs_published.py` | minutes; L = 11 on five nodes |
| the native engine at 8–11 loops against the published data (§4) | `plrun` + `harness/gr3_check.py` (`jobs/gr3_cpu.sh`) | seconds to minutes on one node |
| the twelve-loop correlator from eleven loops (§4, appendix E) | `jobs/l12_endgame.sh` | 1 h 15 min on one node (128 cores, 77 GB) |
| the thirteen-loop correlator (§4) | `jobs/gr8c_chain.sh` with `jobs/gr8b_endgame.sh` | about 72 h on one node with 768 GB |
| the free families and the local 14 → 13 equations (§5) | `harness/family_structure.py`, `harness/gr8k_target.py`, `harness/gr8l_full.py`, `harness/gr10_cusp14.py` (`jobs/gr8k_target.sh`, `jobs/gr8l_full.sh`, `jobs/gr9_cpu.sh`, `jobs/gr10_cusp14.sh`, `jobs/gr10b*.sh`), between steps of the 13-loop run | hours on one node |
| the statistics of the coefficients (§6) | `scripts/paper_tables.py`; the anti-prism, `harness/gr12_m42.py` | about 20 minutes |
| the corrected twelve-loop coefficient (appendix E) | `pltri pub … --terms` (`jobs/gr9_cpu.sh`, check G9-c) + `scripts/paper_row6.py` | minutes on one node |
| the fishnets, the certificate and the ancillary file (§7, appendix B) | `scripts/fishnet_*.py` | minutes |
| the eighteen-point anti-prism, A_9 = 132, its controls and the five coefficients it rests on (§8) | `harness/ap_local.py`, `harness/ap_inputs.py` (`jobs/ap_local.sh`); the figures, `scripts/antiprism_figures.py` | about 15 minutes on one node, after the 13-loop run |
| the fibre theorem against a direct enumeration (appendix D) | `scripts/probe_split_equals_unpinch.py`, `scripts/probe_k0_bound.py` | minutes |
| the 13-loop file and the released dataset (appendix A) | `jobs/gr12_l13.sh`, `release/export_1_11.sh`, `jobs/gr12_l12.sh`, `release/build.sh` | hours |

## Licence

MIT (`LICENSE`). nauty, planarity, Boost and Thrust are external dependencies under their own licences.
