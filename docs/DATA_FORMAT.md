# f-graphs data format

How the f-graph dataset in `data/f_graphs/` is encoded. Primary source:
`docs/correlation_function_tools_walkthrough.txt` (ancillary documentation of
arXiv:2503.15593, "The Four-Point Correlator of Planar sYM at Twelve Loops");
everything below was verified computationally against the data in July 2026.

## Files

| File | Loop L | Rows | Format |
|---|---|---|---|
| `f_graph_<L>.parquet`, L = 1..11 | L | 1, 1, 1, 3, 7, 31, 164, 1 430, 13 936, 152 009, 1 697 302 | parquet, columns `Dial` / `Coefficients` / `Numerators` |
| `f_graph_12.parquet` | 12 | 19 212 867 | same columns (converted from the raw text by `scripts/convert_loop12.py`) |
| `f_graph_13.parquet` | 13 | 48 973 562 (696 805 459 nonzero f-graphs) | same columns, **nonzero rows only**, written by this repo (below); sha256 `e102bbe5…` |

The parquet columns are exactly the three `|`-separated parts of the raw
line-per-graph string format `dial|coefficients|numerators` the data shipped
in, so the same parsers handle both. The raw `f_graph_12.txt` is no longer on
disk — it was deleted after conversion (`docs/DATASET_CONSOLIDATION.md`).

- **One row = one plane-embedded denominator graph together with all its
  f-graphs**: the row's `Numerators` (`;`-separated) and `Coefficients` (one
  character per numerator) are parallel lists. An f-graph = (denominator graph,
  one numerator).
- **Loop indexing is unshifted**: `f_graph_L` ↔ loop L ↔ graphs on L+4 vertices.
- For L ≤ 12 this is the **complete** planar graph data (`importCompletePlanarData` in the
  paper's package): rows whose coefficients are all zero (non-contributing
  denominators) are included. **Loop 13 is not**: it is this repository's file, nonzero rows only (below). E.g. loop 6 has 31 rows, of which 24 admit
  non-vanishing numerators.

## Vertex letters

Vertices are letters `a`..`p` → 1..16 (loop L uses the first L+4 letters); loop 13 adds `q` → 17
(`fgraphs.LETTER_TO_NODE`).

## `Dial` — the denominator graph (plane embedding)

Comma-separated list of one "dial" per vertex: field k (0-indexed, vertex k+1)
is the string of that vertex's neighbours **in clockwise order** of the plane
embedding. Example: a dial list beginning `bced,...` means vertex `a` has edges
to `b, c, e, d` in that clockwise order.

- The plain edge list is the deduped union of (vertex, neighbour) pairs — each
  edge appears in both endpoints' dials. `bootstrap_rules.fgraphs.parse_dial`
  does this.
- The clockwise ordering is redundant for the edge list but encodes the **plane
  embedding** — it is what makes faces/cycles and the Poincaré-dual graph
  extractable, which the graphical rules need. Do not throw it away when
  implementing the rules.

## `Numerators` — the f-graph numerators

`;`-separated, one entry per f-graph sharing this denominator; the empty string
is the trivial numerator (e.g. loop-6 row `...|b| ` — a single f-graph with
numerator 1).

Each entry encodes a product of factors x[v, w] (v < w alphabetically) as
comma-separated fields:

- **Field 0** is the sorted list of *distinct first arguments* v.
- **Field i ≥ 1** lists the partners w of the i-th first argument, one letter
  per factor; a repeated letter means a repeated factor (a power).

Worked examples from the walkthrough (lines 173–186), useful as test cases:

| Encoding | Factor pairs | Numerator |
|---|---|---|
| `acd,bb,e,f` | {a,b},{a,b},{c,e},{d,f} | x[a,b]² · x[c,e] · x[d,f] |
| `abe,bd,c,f` | {a,b},{a,d},{b,c},{e,f} | x[a,b] · x[a,d] · x[b,c] · x[e,f] |
| `ab,c,d` | {a,c},{b,d} | x[a,c] · x[b,d] |

## `Coefficients` — rational coefficient per f-graph

One character per numerator entry, decoded via the 70-character map
`coefficientDecodingRule` (walkthrough lines 188–259), transcribed as
`bootstrap_rules.fgraphs.COEFF_DECODE`. Examples: `a`→1, `A`→−1, `b`→2,
`c`→1/2, `7`→−42, `0`→0. Lower/upper case pairs are sign partners.

- A denominator contributes to the correlator iff **any** coefficient char is
  non-`'0'` (`fgraphs.label_from_coefficients`).
- **The loop-13 extension** (`scientific_log/gpu_rewrite/GR12_PREREG.md` §1). Loop 13 has 82 distinct values, 14 of
  them outside the published alphabet. They take 14 new characters, `fgraphs.COEFF_DECODE_EXT`:

  | `#` | `&` | `.` | `/` | `:` | `<` | `=` | `>` | `?` | `@` | `^` | `_` | `{` | `}` |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | −6 | −19/4 | −35/8 | −33/8 | −29/8 | −25/8 | −23/8 | 29/8 | 31/8 | 35/8 | 9/2 | 19/4 | 11/2 | 6 |

  Read the files with `fgraphs.COEFF_DECODE_ALL` (= `COEFF_DECODE` + the extension; `decode_coefficients` and
  `datasets.load_loop` do). `COEFF_DECODE` itself stays the published 70. The packed loop inputs keep their own frozen
  byte table (`packed_input.PACKED_COEFF_CHARS`), so the extension re-indexes nothing. In the paper's
  `correlator_tools.m`, extend `coefficientDecodingRule` with the same map: unpatched, it returns an extended
  character as a string, without an error.

## `f_graph_13.parquet` — written here, not by the authors

The completed L = 13 vector of `scientific_log/gpu_rewrite` (GR-11: closed, CORE_CERTIFIED, coverage unmeasured; the
two free families' values from GR-10 / GR-10b alone), transcribed by GR-12 (`harness/gr12_export.py`):
- **Not from the authors or Hugging Face:** written by this repository.
- **Nonzero rows only.** A row carries only the nonzero numerators of its denominator, so a row's numerator count is
  its nonzero count, not the denominator's full numerator count; the zero sector is not enumerated at L = 13. **A
  numerator absent from this file is not known to be zero.**
- **The value convention:** the run's values. Loop 12's row 6 (`1a4288ab…`) entered the run as 25/8 (the triangle
  rule's value, the 2026-09-01 candidate erratum), not the published 57/8.
- **Our labelling.** The vertex letters are the nauty canonical labelling of the solid denominator alone; each dial
  list starts at its smallest letter, and of the two mirror embeddings the lexicographically smaller dial string is
  kept. A numerator is the smallest image under the denominator's full automorphism group. Rows are sorted by dial,
  numerators within a row by their string. Any labelling of the same plane graph is equally valid; this one makes the
  file reproducible byte for byte, given the same inputs and versions: pynauty 2.8.8.1's canonical labelling (engine
  `nauty`, the project's degree colouring), pyarrow 25.0.0 at the frozen writer settings (zstd 1, dictionary, 500k
  rows per row group, format 2.6). Measured on two samples (the GR-12 review: 1,200 rows, 27,603 f-graphs;
  `harness/gr12_conv.py`: 2,450 rows from all 98 row groups, 33,197 f-graphs, with negative controls): the labelling
  is the canonical one and every numerator the smallest image, in every case.
- **The values:** 82 distinct, from **−42** (one f-graph, row 4,039,253: the rung pre-image of the 16-point anti-prism,
  whose coefficient A₈ = −42 it inherits by the square rule) to **+14** (49 f-graphs); ±1/8 … ±1 carry 97 %.
- **In the paper's `correlator_tools.m`:** its string-level functions (`graphCoefficients`, `graphNumerators`,
  `graphDials`, `graphFaces`) read rows rendered as `dial|coefficients|numerators` lines, the trivial numerator as a
  single space, once `coefficientDecodingRule` is extended (above). Its loaders stop at 12 loops.
- **The footer** (key `gr12`, JSON): the source run and its `CORE_CERTIFIED.json` sha256, the counts, the alphabet
  extension, the value convention, the label.
- Verified against the run digest by digest, every dial checked as a plane embedding, and the same writer gated
  against the published data at L = 8..12 (GR-12's verdict in `scientific_log/gpu_rewrite/notes.md`).

## Sanity anchors (verified)

- Loop 7: 164 rows, 107 contributing / 57 all-zero.
- Parquet-derived denominator graphs at loop 7 match the independent
  `den_graph_data_7.npz` of the ML repo (same WL-hash + label multisets).
- Total 12-loop count 19 212 867 matches `planarGraphStrings[12]//Length` in
  the walkthrough.

## Provenance

Loops 1..12: decoded from the ancillary data / HuggingFace repo of arXiv:2503.15593
(`https://huggingface.co/datasets/shicanxin/correlator_12loops`). The parquet
conversion was done in the sibling repo
`/data/dust/user/gdian/gnns-for-bootstrap`; see its
`scientific_log/new_file_format_adaptation/decision_log.md` for the full
verification trail.
