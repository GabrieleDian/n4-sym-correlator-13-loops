"""Parsers and converter for the f-graphs parquet dataset (arXiv:2503.15593).

The dataset lives in ``data/f_graphs/f_graph_<L>.parquet`` (loop orders L=1..11),
one row per plane-embedded denominator graph (d-graph) with three string columns:

- ``Dial``:         comma-separated per-vertex clockwise neighbour lists encoding
                    the plane embedding of the d-graph (letters a..q = nodes 1..17;
                    loops <= 12 use a..p, loop 13 needs q).
- ``Coefficients``: one character per numerator, decodable to a rational via
                    COEFF_DECODE_ALL (COEFF_DECODE plus the L = 13 extension). The d-graph's binary label is 0 iff all chars
                    are '0'.
- ``Numerators``:   ';'-separated numerator encodings (one f-graph per numerator;
                    "" = trivial numerator). Not parsed here — see the format
                    walkthrough in data/f_graphs/correlation_function_tools_walkthrough.txt
                    for the encoding when f-graph-level work needs it.

``convert_loop`` writes npz files with the exact contract expected by
ml_correlator.features.loader / graph_builder: object array ``edges`` of 1-based
(i, j) tuple lists, int64 binary ``coefficients``.

NOTE: the shipped data/den_graph_data_<L>.npz files use a different (isomorphic)
vertex labelling per graph, so per-node feature files computed for one source must
never be mixed with graphs from the other.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np

LETTER_TO_NODE = {chr(ord("a") + i): i + 1 for i in range(17)}  # a->1 ... q->17 (q: loop 13, GR-12)

# Transcribed from correlation_function_tools_walkthrough.txt (coefficientDecodingRule).
COEFF_DECODE = {
    "a": Fraction(1), "b": Fraction(2), "c": Fraction(1, 2), "d": Fraction(3, 2),
    "e": Fraction(5), "f": Fraction(1, 4), "g": Fraction(3, 4), "h": Fraction(5, 4),
    "i": Fraction(7, 4), "j": Fraction(5, 2), "k": Fraction(9, 4), "l": Fraction(14),
    "m": Fraction(4), "n": Fraction(3), "o": Fraction(11, 4), "p": Fraction(1, 8),
    "q": Fraction(3, 8), "r": Fraction(5, 8), "s": Fraction(7, 8), "t": Fraction(9, 8),
    "u": Fraction(11, 8), "v": Fraction(13, 8), "w": Fraction(17, 8),
    "x": Fraction(15, 8), "y": Fraction(19, 8), "z": Fraction(21, 8),
    "(": Fraction(17, 4), "[": Fraction(7, 2), "!": Fraction(13, 4),
    "+": Fraction(15, 4), "$": Fraction(27, 8),
    "A": Fraction(-1), "B": Fraction(-2), "C": Fraction(-1, 2), "D": Fraction(-3, 2),
    "E": Fraction(-5), "F": Fraction(-1, 4), "G": Fraction(-3, 4), "H": Fraction(-5, 4),
    "I": Fraction(-7, 4), "J": Fraction(-5, 2), "K": Fraction(-9, 4), "L": Fraction(-14),
    "M": Fraction(-4), "N": Fraction(-3), "O": Fraction(-11, 4), "P": Fraction(-1, 8),
    "Q": Fraction(-3, 8), "R": Fraction(-5, 8), "S": Fraction(-7, 8), "T": Fraction(-9, 8),
    "U": Fraction(-11, 8), "V": Fraction(-13, 8), "W": Fraction(-17, 8),
    "X": Fraction(-15, 8), "Y": Fraction(-19, 8), "Z": Fraction(-21, 8),
    ")": Fraction(-17, 4), "]": Fraction(-7, 2), "'": Fraction(-13, 4),
    "-": Fraction(-15, 4), "*": Fraction(-27, 8),
    "0": Fraction(0), "1": Fraction(25, 8), "2": Fraction(23, 8), "3": Fraction(33, 8),
    "4": Fraction(-9, 2), "5": Fraction(57, 8), "6": Fraction(-10), "7": Fraction(-42),
}

# gpu_rewrite GR-12 (GR12_PREREG.md section 1): the 14 values of the completed
# loop-13 vector outside COEFF_DECODE, sorted ascending, on the first 14 safe
# characters in ASCII order (not | ; , % " \ backquote, not a digit). The
# published alphabet above is unchanged, and the packed inputs' byte table is
# frozen apart from both (packed_input.PACKED_COEFF_CHARS).
COEFF_DECODE_EXT = {
    "#": Fraction(-6), "&": Fraction(-19, 4), ".": Fraction(-35, 8), "/": Fraction(-33, 8),
    ":": Fraction(-29, 8), "<": Fraction(-25, 8), "=": Fraction(-23, 8), ">": Fraction(29, 8),
    "?": Fraction(31, 8), "@": Fraction(35, 8), "^": Fraction(9, 2), "_": Fraction(19, 4),
    "{": Fraction(11, 2), "}": Fraction(6),
}
# What a reader of the f_graph_<L>.parquet files decodes with (loop 13 needs it).
COEFF_DECODE_ALL = {**COEFF_DECODE, **COEFF_DECODE_EXT}


def parse_dial(dial: str) -> list:
    """Decode a Dial string into a deduped, sorted list of 1-based (i, j) edges.

    Dial field k (0-indexed) lists the clockwise neighbour letters of vertex k+1.
    Each edge appears in both endpoints' dials and is emitted once, as (min, max).
    """
    edges = set()
    for k, dial_k in enumerate(dial.split(",")):
        v = k + 1
        for ch in dial_k:
            w = LETTER_TO_NODE[ch]
            edges.add((v, w) if v < w else (w, v))
    return sorted(edges)


def parse_numerator(num: str) -> dict:
    """Decode a Numerators entry into {(i, j): multiplicity} of dashed edges.

    Encoding (docs/DATA_FORMAT.md): comma-separated fields; field 0 is the
    sorted list of distinct first arguments v of the factors x[v, w]; field
    k >= 1 lists the partners w of the k-th first argument, one letter per
    factor (a repeated letter = a repeated factor). The empty/blank string is
    the trivial numerator (no dashed edges).

    Example: "acd,bb,e,f" -> x[a,b]^2 x[c,e] x[d,f]
             -> {(1, 2): 2, (3, 5): 1, (4, 6): 1}
    """
    num = num.strip()
    if not num:
        return {}
    fields = num.split(",")
    firsts = fields[0]
    if len(fields) != len(firsts) + 1:
        raise ValueError(f"malformed numerator {num!r}: "
                         f"{len(firsts)} first-args but {len(fields) - 1} partner fields")
    edges: dict = {}
    for first, partners in zip(firsts, fields[1:]):
        v = LETTER_TO_NODE[first]
        for ch in partners:
            w = LETTER_TO_NODE[ch]
            if v == w:
                raise ValueError(f"self-paired factor x[{first},{ch}] in {num!r}")
            e = (v, w) if v < w else (w, v)
            edges[e] = edges.get(e, 0) + 1
    return edges


def parse_rotation(dial: str) -> tuple:
    """Decode a Dial string into the rotation system of the plane embedding.

    Returns a tuple with one entry per vertex: the tuple of its 1-based
    neighbours in the clockwise order of the embedding.
    """
    return tuple(
        tuple(LETTER_TO_NODE[ch] for ch in dial_k)
        for dial_k in dial.split(",")
    )


def label_from_coefficients(coeff_str: str) -> int:
    """Binary d-graph label: 0 iff every per-numerator coefficient char is '0'."""
    return 0 if set(coeff_str) <= {"0"} else 1


def decode_coefficients(coeff_str: str) -> list:
    """Decode a Coefficients string into per-numerator rational values."""
    return [COEFF_DECODE_ALL[ch] for ch in coeff_str]


def convert_loop(parquet_path, out_npz_path, batch_size=100_000) -> dict:
    """Convert one f_graph_<L>.parquet into a den_graph_data-style npz.

    Reads the parquet in batches so raw column strings are never all resident,
    but the parsed graphs ARE accumulated in memory until the single
    ``np.savez_compressed`` call (the npz contract is one object array), so
    peak RAM scales with the total graph count — a few GB for loop 11
    (1.7M rows). Writes ``edges`` (object array of 1-based tuple lists) +
    ``coefficients`` (int64 0/1 labels). Returns summary stats.
    """
    import pyarrow.parquet as pq

    parquet_path = Path(parquet_path)
    out_npz_path = Path(out_npz_path)

    edges_list = []
    labels = []
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["Dial", "Coefficients"]):
        dials = batch.column("Dial").to_pylist()
        coeffs = batch.column("Coefficients").to_pylist()
        edges_list.extend(parse_dial(d) for d in dials)
        labels.extend(label_from_coefficients(c) for c in coeffs)

    edges_arr = np.empty(len(edges_list), dtype=object)
    edges_arr[:] = edges_list
    labels_arr = np.asarray(labels, dtype=np.int64)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, edges=edges_arr, coefficients=labels_arr)

    n_nodes = max((max(max(e) for e in g) for g in edges_list), default=0)
    return {
        "n_graphs": len(labels),
        "n_pos": int(labels_arr.sum()),
        "n_neg": int((labels_arr == 0).sum()),
        "max_node": n_nodes,
        "out": str(out_npz_path),
    }
