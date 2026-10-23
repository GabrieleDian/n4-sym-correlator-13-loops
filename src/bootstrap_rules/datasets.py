"""Loading the f-graph dataset into FGraphs, with canonical indices.

One parquet row = one plane-embedded denominator graph with parallel
';'-separated Numerators and per-character Coefficients. An f-graph is one
(row, numerator) pair; f-graphs of a loop are globally indexed in file order
(row-major, numerator position within row).
"""

from fractions import Fraction
from pathlib import Path

from .fgraphs import COEFF_DECODE_ALL
from .graph import fgraph_from_row

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "f_graphs"


def iter_rows(loop, data_dir=None, columns=("Dial", "Coefficients", "Numerators"),
              source=None):
    """Yield (Dial, Coefficients, Numerators) per row of a loop's parquet file.

    `source`: an already-open binary file object to read instead of the
    pathname. A caller that must know WHICH file it consumed (the pipeline's
    checkpoint identity) opens the descriptor itself, fstats it, and passes
    it here — a pathname can be atomically replaced between any stat and the
    open (review round 8, the ABA swap).
    """
    import pyarrow.parquet as pq

    path = Path(data_dir or DATA_DIR) / f"f_graph_{loop}.parquet"
    pf = pq.ParquetFile(source if source is not None else path)
    for batch in pf.iter_batches(batch_size=50_000, columns=list(columns)):
        cols = [batch.column(c).to_pylist() for c in columns]
        yield from zip(*cols)


def split_numerators(numerators_str):
    """The ';'-separated numerator entries of a row (one per f-graph)."""
    return numerators_str.split(";")


class LoopData:
    """All f-graphs of one loop order.

    Attributes:
      loop, n: loop order and vertex count (n = loop + 4)
      fgraphs: list of FGraph, in global index order
      coeffs: parallel list of Fraction coefficients
      row_of: parallel list of (row_index, numerator_position)
    """

    def __init__(self, loop, fgraphs, coeffs, row_of):
        self.loop = loop
        self.n = loop + 4
        self.fgraphs = fgraphs
        self.coeffs = coeffs
        self.row_of = row_of

    def __len__(self):
        return len(self.fgraphs)


def load_loop(loop, data_dir=None, keep_rotation=False, source=None):
    fgraphs, coeffs, row_of = [], [], []
    for r, (dial, coeff_str, nums_str) in enumerate(
            iter_rows(loop, data_dir, source=source)):
        nums = split_numerators(nums_str)
        if len(nums) != len(coeff_str):
            raise ValueError(
                f"loop {loop} row {r}: {len(nums)} numerators vs "
                f"{len(coeff_str)} coefficient chars"
            )
        for k, (num, ch) in enumerate(zip(nums, coeff_str)):
            fgraphs.append(fgraph_from_row(dial, num, keep_rotation=keep_rotation))
            coeffs.append(Fraction(COEFF_DECODE_ALL[ch]))
            row_of.append((r, k))
    return LoopData(loop, fgraphs, coeffs, row_of)


def cert_index(loop_data):
    """Map canonical cert -> global f-graph index. Certs must be unique
    (the dataset stores each planar f-graph exactly once)."""
    from .symmetry import graph_key

    index = {}
    for i, fg in enumerate(loop_data.fgraphs):
        cert, _ = graph_key(fg)
        if cert in index:
            raise ValueError(
                f"duplicate f-graph in loop {loop_data.loop}: "
                f"indices {index[cert]} and {i}"
            )
        index[cert] = i
    return index
