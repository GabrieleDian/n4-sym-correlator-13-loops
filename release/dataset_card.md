---
license: cc-by-4.0
pretty_name: The four-point correlator of planar N=4 SYM through 13 loops (nonzero f-graphs)
tags:
  - physics
  - high-energy-physics
  - amplitudes
  - scattering-amplitudes
  - graphs
size_categories:
  - 100M<n<1B
configs:
  - config_name: loop_13
    data_files: f_graphs/f_graph_13.parquet
  - config_name: loop_12
    data_files: f_graphs/f_graph_12.parquet
  - config_name: loop_11
    data_files: f_graphs/f_graph_11.parquet
  - config_name: loop_10
    data_files: f_graphs/f_graph_10.parquet
  - config_name: loop_9
    data_files: f_graphs/f_graph_9.parquet
  - config_name: loop_8
    data_files: f_graphs/f_graph_8.parquet
  - config_name: loop_7
    data_files: f_graphs/f_graph_7.parquet
  - config_name: loop_6
    data_files: f_graphs/f_graph_6.parquet
  - config_name: loop_5
    data_files: f_graphs/f_graph_5.parquet
  - config_name: loop_4
    data_files: f_graphs/f_graph_4.parquet
  - config_name: loop_3
    data_files: f_graphs/f_graph_3.parquet
  - config_name: loop_2
    data_files: f_graphs/f_graph_2.parquet
  - config_name: loop_1
    data_files: f_graphs/f_graph_1.parquet
---

# The four-point correlator of planar N=4 SYM through 13 loops

The integrand of the four-point correlation function of stress-tensor multiplets in planar 𝒩 = 4 super Yang–Mills
theory at loop orders L = 1 … 13, as its **nonzero f-graphs** with their rational coefficients.
- **Loops 1–12** reproduce the published results of J. L. Bourjaily, S. He, C. Shi and Y. Tang,
  [arXiv:2503.15593](https://arxiv.org/abs/2503.15593), with **one corrected coefficient at 12 loops** (below).
- **Loop 13** is new: it is computed in the accompanying paper (G. Dian, "The four-point correlator integrand of planar N=4 SYM at thirteen loops", [arXiv:2612.50423](https://arxiv.org/abs/2612.50423)) from the 12-loop
  data by the graphical bootstrap rules.

## Files

```
f_graphs/f_graph_<L>.parquet   # L = 1 … 13: one nonzero f-graph per row
SHA256SUMS
```

| L | f-graphs (nonzero) | L | f-graphs (nonzero) |
|---:|---:|---:|---:|
| 1 | 1 | 8 | 1,060 |
| 2 | 1 | 9 | 10,525 |
| 3 | 1 | 10 | 136,433 |
| 4 | 3 | 11 | 2,048,262 |
| 5 | 7 | 12 | 35,503,735 |
| 6 | 26 | **13** | **696,805,459** |
| 7 | 127 | | |

## Format

One row per f-graph: a plane-embedded **denominator** graph on L + 4 vertices together with a **numerator**. Only
f-graphs with a nonzero coefficient are listed.

| column | type | content |
|---|---|---|
| `Dial` | string | the denominator: one comma-separated field per vertex, its neighbours in **clockwise** order of the plane embedding |
| `Numerator` | string | the numerator, a product of x[v,w] (v < w); `''` = 1 |
| `coeff_num` | int32 | the coefficient's numerator |
| `coeff_den` | int32 | the coefficient's denominator, > 0 (the fraction is in lowest terms) |

**Vertices** are the letters `a`, `b`, … `q` (`a` = 1). The f-graph has L + 4 vertices.

**`Numerator`** is in the notation of arXiv:2503.15593:
- comma-separated fields, field 0 being the sorted distinct first arguments;
- field i lists the partners of the i-th one, a repeated letter meaning a power.
- Examples: `ab,c,d` = x[a,c]·x[b,d]; `acd,bb,e,f` = x[a,b]²·x[c,e]·x[d,f].

**One labelling convention at every loop (L ≥ 2):**
- the letters are nauty's canonical labelling of the solid denominator graph;
- each dial list starts at its smallest letter, and of the two mirror embeddings the lexicographically smaller dial
  string is kept;
- the numerator is the smallest image under the denominator's automorphism group;
- rows are sorted by `Dial`, then `Numerator`.

So an f-graph has exactly one row, and the same graph is written the same way wherever it is computed.

**Loop 1** is the exception: its one f-graph, K₅, is not planar, so it has no clockwise embedding. Its row is the
authors' as published.

**Absent rows:**
- at **L ≤ 12** the published data is complete, so an f-graph absent from the file has coefficient 0;
- at **L = 13** only the nonzero sector was computed, so **a numerator absent from `f_graph_13.parquet` is not known
  to be zero.**

## The 12-loop correction

One 12-loop coefficient differs from arXiv:2503.15593:

| f-graph | published | here |
|---|---:|---:|
| row 6 of the authors' 12-loop file, numerator 1; here the row with `Dial` = `bcde,aelp,apkd,acmo,aonb,ghmj,fjni,fiom,gnoh,fklg,cpjm,bnjp,dkfh,eigl,dhie,blkc`, `Numerator` = `''` | 57/8 | **25/8** |

The evidence for 25/8:
- **Equations:** with 25/8, the 12-loop coefficients satisfy all 77,060,875 triangle-rule equations of 12 → 11.
  With the published 57/8 exactly one fails, the equation at that f-graph's one triangle image, by a residual of 4.
- **Where the value comes from:** this f-graph has no double triangle, so the cusp rule does not see it, and its
  value is fixed by that triangle-rule equation alone. Our complete 12-loop computation from the 11-loop data arrives
  at 25/8 through the same equation.
- **Everything else is unchanged:** that solve reproduces all other 35,503,734 published nonzero coefficients exactly.
- **Consistency with loop 13:** the 13-loop coefficients were computed with 25/8.

## How loop 13 was computed

- **The rules:** the 13 → 12 cusp (double-triangle) and triangle rules, solved exactly with the 12-loop coefficients
  as input. Every equation holds exactly with the values listed.
- **The free families:** two one-parameter families that those rules leave free were fixed by local 14 → 13 cusp
  equations.
- **Not measured:** the completeness of the nonzero sector, i.e. that no nonzero graph was missed.
- **Values:** 82 distinct, from −42 to +14. The −42 is the 13-loop f-graph that inherits A₈ = −42 from the 16-point
  anti-prism.

## Loading

```python
import pandas as pd
from fractions import Fraction
from huggingface_hub import hf_hub_download

path = hf_hub_download("Gabriele-dian/n4-sym-correlator-13-loops", "f_graphs/f_graph_10.parquet", repo_type="dataset")
df = pd.read_parquet(path)                                  # Dial, Numerator, coeff_num, coeff_den
df["coeff"] = [Fraction(int(p), int(q)) for p, q in zip(df.coeff_num, df.coeff_den)]
```

With `datasets`: `load_dataset("Gabriele-dian/n4-sym-correlator-13-loops", "loop_10")`. Loop 13 is about 4.7 GB on
disk, and much more in memory: read it by row group (`pyarrow.parquet.ParquetFile(path).iter_batches()`), at
1,000,000 rows per group.

**The paper's layout.** The authors' line format is one row per denominator, `dial|coefficients|numerators`. To get it
back, group by `Dial` and join the numerators with `;`. The coefficients use the paper's `coefficientDecodingRule`
characters where they exist. Fourteen 13-loop values are outside that 70-character table: −6, ±19/4, −35/8, −33/8,
−29/8, −25/8, −23/8, 29/8, 31/8, 35/8, 9/2, 11/2, 6.

`SHA256SUMS` lists every file's sha256. Each file's parquet footer (key `n4ds`) records its source, its counts, its
value histogram and, at loop 12, the correction.

## Citation

Loops 1–12, and the f-graph notation:

> J. L. Bourjaily, S. He, C. Shi and Y. Tang, *The Four-Point Correlator of Planar sYM at Twelve Loops*,
> [arXiv:2503.15593](https://arxiv.org/abs/2503.15593).

Loop 13, and the 12-loop correction: the accompanying paper (G. Dian, "The four-point correlator integrand of planar N=4 SYM at thirteen loops", [arXiv:2612.50423](https://arxiv.org/abs/2612.50423)).

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Loops 1–12 are derived from arXiv:2503.15593, with
attribution.
