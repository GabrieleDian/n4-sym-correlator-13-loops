"""Rung equivalence (scientific_log/rung_equivalence/PLAN.md): admissibility,
streaming square-move analysis, and the bottom-up memoized normal-form pass.

The rung-rule move is `rules/square.apply_square` on a one-loop square of a
loop-L f-graph; a move is **admissible** iff its image is a dataset f-graph
at loop L-1, decided by cert-digest lookup (§3.2: dataset admissibility, so
the non-planar K5 image at L-1 = 1 is admissible). Everything persisted is
keyed by the engine-independent pair (loop, global index); certs/digests are
transient within a single-engine run.

WS-A (the C1 decision procedure): process loops bottom-up, memoize the
normal form NF of every graph in per-loop arrays. For each graph, enumerate
*all* deduped moves, look up the memoized NF of every admissible image, and
form the NF set — a singleton assigns NF(F); anything larger is a C1
violation witness, recorded with full move data (the pass never crashes on a
violation, it degrades to set-valued NF). A graph with no admissible move is
rung-irreducible: NF(F) = (L, index-of-F).

The pass also re-asserts K-0 (every `image_is_fgraph` image is a dataset
member) at every loop and checks K-3 edge-wise (c(F) = c(G) for every
admissible move edge) against the streamed shipped coefficients.

Streaming design rule (PLAN.md §6): never `load_loop(11)` — workers iterate
row shards (`outofcore.row_index` / `plan_shards`) and write per-shard
parquet; the parent concatenates in shard order, which is global index order.
"""

import json
import time
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

from .canonical import cert_digest
from .datasets import DATA_DIR, split_numerators
from .fgraphs import COEFF_DECODE
from .graph import fgraph_from_row
from .outofcore import plan_shards, row_index
from .rules.square import apply_square, square_faces
from .symmetry import graph_key

_INTERNED = {ch: Fraction(v) for ch, v in COEFF_DECODE.items()}

# image flags, same convention as outofcore spill records
FLAG_FGRAPH = 0        # simple, connected, planar: must be a dataset member (K-0)
FLAG_DOUBLE_POLE = 1
FLAG_DISCONNECTED = 2
FLAG_NON_PLANAR = 3


# --------------------------------------------------------------------------
# streaming iteration
# --------------------------------------------------------------------------

def _iter_rows_slice(loop, row_lo, row_hi, columns, data_dir=None):
    """Yield (row, column tuple) for rows in [row_lo, row_hi).

    Batches entirely below row_lo are skipped without Python conversion, so
    a late shard does not pay list conversion for the whole file prefix.
    """
    import pyarrow.parquet as pq

    path = Path(data_dir or DATA_DIR) / f"f_graph_{loop}.parquet"
    pf = pq.ParquetFile(path)
    r = 0
    for batch in pf.iter_batches(batch_size=50_000, columns=list(columns)):
        n = batch.num_rows
        if r + n <= row_lo:
            r += n
            continue
        if r >= row_hi:
            break
        cols = [batch.column(c).to_pylist() for c in columns]
        for tup in zip(*cols):
            if r >= row_hi:
                return
            if r >= row_lo:
                yield r, tup
            r += 1


def iter_shard_fgraphs(loop, shard, offsets, data_dir=None):
    """Yield (global_index, fg, coeff) for one plan_shards shard.

    shard = (row_lo, row_hi, num_lo, num_hi); num_lo/num_hi slice a heavy
    row (row_hi must then be row_lo + 1), as in outofcore.
    """
    row_lo, row_hi, num_lo, num_hi = shard
    for r, (dial, coeff_str, nums_str) in _iter_rows_slice(
            loop, row_lo, row_hi,
            ("Dial", "Coefficients", "Numerators"), data_dir):
        base = offsets[r]
        nums = split_numerators(nums_str)
        if len(nums) != len(coeff_str):
            raise ValueError(f"loop {loop} row {r}: numerator/coefficient "
                             f"count mismatch")
        if num_lo is not None:
            nums = nums[num_lo:num_hi]
            coeff_str = coeff_str[num_lo:num_hi]
        for k, (num, ch) in enumerate(zip(nums, coeff_str), start=num_lo or 0):
            yield base + k, fgraph_from_row(dial, num), _INTERNED[ch]


# --------------------------------------------------------------------------
# admissibility: cert-digest index of a loop
# --------------------------------------------------------------------------

def _digest_shard(args):
    loop, shard, offsets, data_dir = args
    return [(cert_digest(graph_key(fg)[0]), i)
            for i, fg, _ in iter_shard_fgraphs(loop, shard, offsets, data_dir)]


def digest_index(loop, data_dir=None, processes=1, target_fgraphs=25_000):
    """{cert_digest(canonical cert): global index} for a loop, streamed.

    The transient, single-engine analogue of datasets.cert_index; raises on
    digest collisions (the dataset stores each f-graph exactly once).
    """
    counts, offsets = row_index(loop, data_dir)
    shards = plan_shards(counts, offsets, target_fgraphs)
    tasks = [(loop, s, offsets, data_dir) for s in shards]
    if processes > 1:
        with get_context("fork").Pool(processes) as pool:
            chunks = pool.map(_digest_shard, tasks)
    else:
        chunks = map(_digest_shard, tasks)
    index = {}
    for chunk in chunks:
        for d, i in chunk:
            if d in index:
                raise ValueError(f"cert-digest collision in loop {loop}: "
                                 f"indices {index[d]} and {i}")
            index[d] = i
    if len(index) != offsets[-1]:
        raise ValueError(f"loop {loop}: {len(index)} digests for "
                         f"{offsets[-1]} f-graphs")
    return index


# --------------------------------------------------------------------------
# per-graph move analysis (shared by the equation generator and the NF pass)
# --------------------------------------------------------------------------

def classify_image(mv):
    """Image flag of a SquareMove (FLAG_* constants)."""
    if mv.double_pole:
        return FLAG_DOUBLE_POLE
    if not mv.connected:
        return FLAG_DISCONNECTED
    if not mv.planar:
        return FLAG_NON_PLANAR
    return FLAG_FGRAPH


def analyze_fgraph(fg, index_prev):
    """All square-rule moves of fg, deduped by image iso-class.

    index_prev: digest -> global index of loop L-1, or None when there is no
    lower loop (L = 1 is the floor of the ambient space: every move is then
    inadmissible and K-0 does not apply).

    Returns (n_faces, moves) with moves a list of (digest, j_or_None, flag):
    j is the dataset index of the image (dataset admissibility: j is not
    None) and flag the FLAG_* class of the image.
    """
    faces = square_faces(fg)
    by_digest = {}
    for z, cycle in faces:
        mv = apply_square(fg, z, cycle)
        d = cert_digest(graph_key(mv.fg_image)[0])
        by_digest.setdefault(d, mv)
    moves = []
    for d, mv in by_digest.items():
        j = index_prev.get(d) if index_prev is not None else None
        moves.append((d, j, classify_image(mv)))
    return len(faces), moves


def move_details(fg, index_prev):
    """(z, cycle, digest, j, flag) per face — witness-grade move data."""
    out = []
    for z, cycle in square_faces(fg):
        mv = apply_square(fg, z, cycle)
        d = cert_digest(graph_key(mv.fg_image)[0])
        j = index_prev.get(d) if index_prev is not None else None
        out.append((z, cycle, d.hex(), j, classify_image(mv)))
    return out


# --------------------------------------------------------------------------
# memoized NF state
# --------------------------------------------------------------------------

class NFData:
    """Normal forms of loops 1..K by (loop, index), array-backed.

    nf_loop[L][i] == -1 marks a set-valued NF (C1 violation below); the set
    then lives in ``multi[(L, i)]`` as a sorted tuple of (loop, index).
    """

    def __init__(self):
        self.nf_loop = {}
        self.nf_index = {}
        self.multi = {}

    def nf_set(self, loop, index):
        l = int(self.nf_loop[loop][index])
        if l < 0:
            return self.multi[(loop, index)]
        return ((l, int(self.nf_index[loop][index])),)


def nf_path(out_dir, loop):
    return Path(out_dir) / f"loop_{loop}.parquet"


def edges_path(out_dir, loop):
    return Path(out_dir) / f"edges_{loop}.parquet"


def violations_path(out_dir, loop):
    return Path(out_dir) / f"violations_{loop}.json"


def load_nf(out_dir, loops):
    """NFData for the given loops from a WS-A output directory."""
    import pyarrow.parquet as pq

    data = NFData()
    for L in loops:
        t = pq.read_table(nf_path(out_dir, L),
                          columns=["index", "nf_loop", "nf_index"])
        idx = t.column("index").to_numpy()
        if not (idx == range(len(idx))).all():
            raise ValueError(f"loop {L} NF parquet is not index-ordered")
        data.nf_loop[L] = t.column("nf_loop").to_numpy()
        data.nf_index[L] = t.column("nf_index").to_numpy()
        vpath = violations_path(out_dir, L)
        if vpath.exists():
            for w in json.loads(vpath.read_text()).get("c1_violations", []):
                data.multi[(L, w["index"])] = tuple(
                    (l, i) for l, i in w["nf_ids"])
    return data


# --------------------------------------------------------------------------
# WS-A: the per-loop NF pass
# --------------------------------------------------------------------------

_PAR = {}  # fork-shared read-only state for pool workers


def _nf_shard(job):
    """One shard of the NF pass. Returns (shard_no, summary dict)."""
    shard_no, shard = job
    loop = _PAR["loop"]
    offsets = _PAR["offsets"]
    data_dir = _PAR["data_dir"]
    index_prev = _PAR["index_prev"]
    coeffs_prev = _PAR["coeffs_prev"]
    nf_prev = _PAR["nf_prev"]
    dataset_adm = _PAR["admissibility"] == "dataset"
    t0 = time.time()

    rows = {k: [] for k in ("index", "n_faces", "n_moves", "n_admissible",
                            "nf_loop", "nf_index", "nf_set_size")}
    edges = []
    k0, k3, c1 = [], [], []
    for i, fg, coeff in iter_shard_fgraphs(loop, shard, offsets, data_dir):
        n_faces, moves = analyze_fgraph(fg, index_prev)
        admissible = []
        for d, j, flag in moves:
            if flag == FLAG_FGRAPH and j is None and index_prev is not None:
                k0.append({"index": i, "digest": d.hex()})
            if (j is not None) if dataset_adm else (flag == FLAG_FGRAPH
                                                    and j is not None):
                admissible.append(j)
        admissible.sort()
        for j in admissible:
            edges.append((i, j))
            if coeff != coeffs_prev[j]:
                k3.append({"index": i, "image_index": j,
                           "c_L": str(coeff), "c_Lm1": str(coeffs_prev[j])})
        if not admissible:
            nf = {(loop, i)}
        else:
            nf = set()
            for j in admissible:
                nf.update(nf_prev.nf_set(loop - 1, j))
        if len(nf) == 1:
            nfl, nfi = next(iter(nf))
        else:
            nfl, nfi = -1, -1
            c1.append({"loop": loop, "index": i,
                       "admissible_images": admissible,
                       "nf_ids": sorted(nf),
                       "moves": move_details(fg, index_prev)})
        rows["index"].append(i)
        rows["n_faces"].append(n_faces)
        rows["n_moves"].append(len(moves))
        rows["n_admissible"].append(len(admissible))
        rows["nf_loop"].append(nfl)
        rows["nf_index"].append(nfi)
        rows["nf_set_size"].append(len(nf))

    _write_shard(shard_no, rows, edges)
    return shard_no, {"n_graphs": len(rows["index"]),
                      "n_faces": sum(rows["n_faces"]),
                      "n_moves": sum(rows["n_moves"]),
                      "n_edges": len(edges),
                      "k0_violations": k0, "k3_mismatches": k3,
                      "c1_violations": c1,
                      "elapsed_s": time.time() - t0}


def _write_shard(shard_no, rows, edges):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp = Path(_PAR["tmp_dir"])
    types = {"index": pa.int64(), "n_faces": pa.int32(),
             "n_moves": pa.int32(), "n_admissible": pa.int32(),
             "nf_loop": pa.int8(), "nf_index": pa.int64(),
             "nf_set_size": pa.int32()}
    pq.write_table(
        pa.table({k: pa.array(v, types[k]) for k, v in rows.items()}),
        tmp / f"nf_{shard_no:05d}.parquet")
    pq.write_table(
        pa.table({"index": pa.array([e[0] for e in edges], pa.int64()),
                  "image_index": pa.array([e[1] for e in edges], pa.int64())}),
        tmp / f"edges_{shard_no:05d}.parquet")


def _concat_shards(paths, out_path):
    """Stream-concatenate parquet shards (shard order = index order).

    All-empty shards still produce a valid empty file with the shards'
    schema (iter_batches yields nothing for zero-row parquet, and e.g.
    edges_1.parquet is legitimately empty — the loop-1 floor)."""
    import pyarrow.parquet as pq

    writer = None
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches():
            if writer is None:
                writer = pq.ParquetWriter(out_path, batch.schema)
            writer.write_batch(batch)
    if writer is None:
        writer = pq.ParquetWriter(out_path, pq.read_schema(paths[0]))
    writer.close()


def nf_pass(loop, out_dir, data_dir=None, processes=1, engine=None,
            admissibility="dataset", target_fgraphs=25_000, progress=None):
    """Run WS-A for one loop; lower loops must already be in out_dir.

    Writes loop_<L>.parquet, edges_<L>.parquet, violations_<L>.json (only if
    non-empty) and meta_<L>.json into out_dir. Returns the summary dict.
    """
    from .outofcore import loop_coeffs
    from .symmetry import set_engine

    if engine:
        set_engine(engine)
    if admissibility not in ("dataset", "abstract"):
        raise ValueError(f"unknown admissibility {admissibility!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    nf_prev = load_nf(out_dir, range(1, loop)) if loop > 1 else NFData()
    index_prev = (digest_index(loop - 1, data_dir, processes)
                  if loop > 1 else None)
    coeffs_prev = loop_coeffs(loop - 1, data_dir) if loop > 1 else []
    t_prep = time.time() - t0

    counts, offsets = row_index(loop, data_dir)
    shards = plan_shards(counts, offsets, target_fgraphs)
    tmp_dir = out_dir / f"tmp_shards_{loop}"
    tmp_dir.mkdir(exist_ok=True)
    _PAR.update(loop=loop, offsets=offsets, data_dir=data_dir,
                index_prev=index_prev, coeffs_prev=coeffs_prev,
                nf_prev=nf_prev, admissibility=admissibility,
                tmp_dir=str(tmp_dir))

    t1 = time.time()
    jobs = list(enumerate(shards))
    summaries = {}
    if processes > 1:
        with get_context("fork").Pool(processes) as pool:
            for shard_no, s in pool.imap_unordered(_nf_shard, jobs):
                summaries[shard_no] = s
                if progress:
                    print(f"  shard {len(summaries)}/{len(jobs)} done "
                          f"({s['n_graphs']} graphs, {s['elapsed_s']:.1f}s)",
                          flush=True)
    else:
        for job in jobs:
            shard_no, s = _nf_shard(job)
            summaries[shard_no] = s
    t_pass = time.time() - t1

    order = sorted(summaries)
    _concat_shards([tmp_dir / f"nf_{k:05d}.parquet" for k in order],
                   nf_path(out_dir, loop))
    _concat_shards([tmp_dir / f"edges_{k:05d}.parquet" for k in order],
                   edges_path(out_dir, loop))
    for p in tmp_dir.iterdir():
        p.unlink()
    tmp_dir.rmdir()

    summary = {
        "loop": loop,
        "engine": engine or _current_engine(),
        "admissibility": admissibility,
        "n_graphs": sum(s["n_graphs"] for s in summaries.values()),
        "n_faces": sum(s["n_faces"] for s in summaries.values()),
        "n_moves_deduped": sum(s["n_moves"] for s in summaries.values()),
        "n_edges": sum(s["n_edges"] for s in summaries.values()),
        "n_shards": len(shards),
        "k0_violations": [v for s in summaries.values()
                          for v in s["k0_violations"]],
        "k3_mismatches": [v for s in summaries.values()
                          for v in s["k3_mismatches"]],
        "c1_violations": [v for s in summaries.values()
                          for v in s["c1_violations"]],
        "prep_s": round(t_prep, 2),
        "pass_wall_s": round(t_pass, 2),
        "pass_core_s": round(sum(s["elapsed_s"] for s in summaries.values()), 2),
        "processes": processes,
    }
    bad = {k: summary[k] for k in
           ("k0_violations", "k3_mismatches", "c1_violations")}
    if any(bad.values()):
        violations_path(out_dir, loop).write_text(
            json.dumps(bad, indent=1, default=_json_default))
    meta = dict(summary)
    for k in ("k0_violations", "k3_mismatches", "c1_violations"):
        meta[f"n_{k}"] = len(meta.pop(k))
    (out_dir / f"meta_{loop}.json").write_text(
        json.dumps(meta, indent=1))
    return summary


# --------------------------------------------------------------------------
# WS-B (M-R2): independent edge scan, cross-tally, union-find, K-6 gate
# --------------------------------------------------------------------------

def _edge_scan_shard(job):
    """One shard of the independent admissible-edge recomputation.

    Deliberately a *different code path* from the WS-A pass: move
    enumeration via rules.square.square_moves (cert-keyed dedup, the
    Phase-2 implementation) instead of analyze_fgraph's digest-keyed
    dedup, with its own freshly built digest index. A bookkeeping bug in
    either path breaks the exact edge-multiset cross-tally (K-6
    discipline, PLAN.md §5 WS-B.2).
    """
    from .rules.square import square_moves

    shard_no, shard = job
    t0 = time.time()
    idx = []
    img = []
    n_graphs = n_irr = 0
    index_prev = _PAR["index_prev"]
    for i, fg, _ in iter_shard_fgraphs(
            _PAR["loop"], shard, _PAR["offsets"], _PAR["data_dir"]):
        n_graphs += 1
        js = sorted(
            j for j in (index_prev.get(cert_digest(cert))
                        for cert in square_moves(fg))
            if j is not None) if index_prev is not None else []
        if not js:
            n_irr += 1
        for j in js:
            idx.append(i)
            img.append(j)

    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table({"index": pa.array(idx, pa.int64()),
                  "image_index": pa.array(img, pa.int64())}),
        Path(_PAR["tmp_dir"]) / f"edges2_{shard_no:05d}.parquet")
    return shard_no, {"n_graphs": n_graphs, "n_edges": len(idx),
                      "n_irreducible": n_irr,
                      "elapsed_s": time.time() - t0}


def edges2_path(out_dir, loop):
    return Path(out_dir) / f"edges2_{loop}.parquet"


def edge_scan(loop, out_dir, data_dir=None, processes=1, engine=None,
              target_fgraphs=25_000, progress=None):
    """Recompute the admissible move edges of one loop independently of the
    WS-A pass; writes edges2_<L>.parquet. Returns the summary dict."""
    from .symmetry import set_engine

    if engine:
        set_engine(engine)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_prev = (digest_index(loop - 1, data_dir, processes)
                  if loop > 1 else None)
    counts, offsets = row_index(loop, data_dir)
    shards = plan_shards(counts, offsets, target_fgraphs)
    tmp_dir = out_dir / f"tmp_edges2_{loop}"
    tmp_dir.mkdir(exist_ok=True)
    _PAR.update(loop=loop, offsets=offsets, data_dir=data_dir,
                index_prev=index_prev, tmp_dir=str(tmp_dir))
    t0 = time.time()
    jobs = list(enumerate(shards))
    summaries = {}
    if processes > 1:
        with get_context("fork").Pool(processes) as pool:
            for shard_no, s in pool.imap_unordered(_edge_scan_shard, jobs):
                summaries[shard_no] = s
                if progress and len(summaries) % 50 == 0:
                    print(f"  edge scan {len(summaries)}/{len(jobs)} shards",
                          flush=True)
    else:
        for job in jobs:
            shard_no, s = _edge_scan_shard(job)
            summaries[shard_no] = s
    order = sorted(summaries)
    _concat_shards([tmp_dir / f"edges2_{k:05d}.parquet" for k in order],
                   edges2_path(out_dir, loop))
    for p in tmp_dir.iterdir():
        p.unlink()
    tmp_dir.rmdir()
    return {"loop": loop,
            "n_graphs": sum(s["n_graphs"] for s in summaries.values()),
            "n_edges": sum(s["n_edges"] for s in summaries.values()),
            "n_irreducible": sum(s["n_irreducible"]
                                 for s in summaries.values()),
            "wall_s": round(time.time() - t0, 2),
            "core_s": round(sum(s["elapsed_s"]
                                for s in summaries.values()), 2)}


def cross_tally_edges(out_dir, loop):
    """Exact multiset (in fact sequence) equality of the WS-A edge list and
    the independent rescan, batchwise. Both writers emit edges in (index,
    image_index) ascending order, so sequence equality == multiset equality.
    Returns (n_edges, n_mismatches)."""
    import pyarrow.parquet as pq

    a = pq.ParquetFile(edges_path(out_dir, loop))
    b = pq.ParquetFile(edges2_path(out_dir, loop))
    if a.metadata.num_rows != b.metadata.num_rows:
        return max(a.metadata.num_rows, b.metadata.num_rows), abs(
            a.metadata.num_rows - b.metadata.num_rows)
    n = bad = 0
    ita = a.iter_batches(batch_size=1 << 16)
    itb = b.iter_batches(batch_size=1 << 16)
    bufa = bufb = None
    while True:
        if bufa is None or not len(bufa[0]):
            batch = next(ita, None)
            if batch is None:
                break
            bufa = (batch.column("index").to_pylist(),
                    batch.column("image_index").to_pylist())
        if bufb is None or not len(bufb[0]):
            batch = next(itb, None)
            if batch is None:
                break
            bufb = (batch.column("index").to_pylist(),
                    batch.column("image_index").to_pylist())
        k = min(len(bufa[0]), len(bufb[0]))
        for x in range(k):
            n += 1
            if bufa[0][x] != bufb[0][x] or bufa[1][x] != bufb[1][x]:
                bad += 1
        bufa = (bufa[0][k:], bufa[1][k:])
        bufb = (bufb[0][k:], bufb[1][k:])
    return n, bad


def union_find_components(out_dir, loops, save_roots=None):
    """WS-B union-find over the *recomputed* edges (edges2), all loops.

    Elements are flat ids: offset[L] + index. Returns stats incl. the K-6
    verdict inputs: component count, irreducible count (out-degree 0 under
    the rescan), and the number of components with != 1 irreducible.
    Optionally saves the root array (np.int64) for WS-C reuse.
    """
    import numpy as np
    import pyarrow.parquet as pq

    loops = list(loops)
    sizes = {}
    for L in loops:
        sizes[L] = pq.ParquetFile(nf_path(out_dir, L)).metadata.num_rows
    offset = {}
    total = 0
    for L in loops:
        offset[L] = total
        total += sizes[L]
    parent = np.arange(total, dtype=np.int64)
    outdeg0 = np.ones(total, dtype=bool)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_edges = 0
    for L in loops:
        if L == loops[0]:
            continue
        pf = pq.ParquetFile(edges2_path(out_dir, L))
        for batch in pf.iter_batches(batch_size=1 << 16):
            for i, j in zip(batch.column("index").to_pylist(),
                            batch.column("image_index").to_pylist()):
                n_edges += 1
                a, b = offset[L] + i, offset[L - 1] + j
                outdeg0[a] = False
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    roots = np.empty(total, dtype=np.int64)
    for x in range(total):
        roots[x] = find(x)
    n_components = len(np.unique(roots))
    n_irreducible = int(outdeg0.sum())
    # K-6: every component contains exactly one irreducible element
    import collections

    irr_per_root = collections.Counter(roots[np.flatnonzero(outdeg0)])
    bad_components = sum(1 for c in irr_per_root.values() if c != 1)
    bad_components += n_components - len(irr_per_root)  # roots with 0 irr
    if save_roots:
        np.save(save_roots, roots)
    return {"total_elements": total, "n_edges": n_edges,
            "n_components": n_components, "n_irreducible": n_irreducible,
            "components_with_not_one_irreducible": bad_components,
            "per_loop_sizes": sizes}


# --------------------------------------------------------------------------
# WS-B.3 (M-R3): critical-pair classification of measured divergences
# --------------------------------------------------------------------------

# precedence-ordered overlap taxonomy of two one-loop squares (z1, C1),
# (z2, C2). Because a center's solid neighbourhood *is* its cycle (degree
# exactly 4), "z2 adjacent to z1", "z2 on C1" and "z1 on C2" are all the
# same condition — the taxonomy needs no separate one-way case.
PATTERNS = ("same_center", "adjacent_centers", "share_edge",
            "share_vertex", "disjoint")


def overlap_pattern(z1, c1, z2, c2):
    if z1 == z2:
        return "same_center"
    s1, s2 = set(c1), set(c2)
    if z1 in s2 or z2 in s1:
        return "adjacent_centers"
    if s1 & s2:
        e1 = {frozenset((c1[k], c1[(k + 1) % 4])) for k in range(4)}
        e2 = {frozenset((c2[k], c2[(k + 1) % 4])) for k in range(4)}
        return "share_edge" if e1 & e2 else "share_vertex"
    return "disjoint"


def _cp_shard(job):
    """Classify every admissible face pair with distinct images of every
    divergent graph in one shard. Returns per-pattern counts, per-pattern
    NF-depth histograms (loop of the common NF; C1 ⇒ single depth), and a
    few witnesses per pattern.

    Two units, do not mix (M-R3 review review): pattern counts / depth
    histograms are per **face pair**; ``image_pairs`` counts the distinct
    (j1, j2) **image pairs** per graph — several face pairs can realize
    the same image pair, so pattern counts sum to >= image_pairs."""
    shard_no, shard = job
    loop = _PAR["loop"]
    index_prev = _PAR["index_prev"]
    nf_prev = _PAR["nf_prev"]
    divergent = _PAR["divergent"]
    counts = {p: 0 for p in PATTERNS}
    depth_hist = {p: {} for p in PATTERNS}
    image_pairs = 0
    nonjoinable = []
    witnesses = {p: [] for p in PATTERNS}
    for i, fg, _ in iter_shard_fgraphs(
            loop, shard, _PAR["offsets"], _PAR["data_dir"]):
        if not divergent[i]:
            continue
        adm = []
        for z, cyc in square_faces(fg):
            mv = apply_square(fg, z, cyc)
            j = index_prev.get(cert_digest(graph_key(mv.fg_image)[0]))
            if j is not None:
                adm.append((z, cyc, j))
        seen_image_pairs = set()
        for a in range(len(adm)):
            for b in range(a + 1, len(adm)):
                z1, c1, j1 = adm[a]
                z2, c2, j2 = adm[b]
                if j1 == j2:
                    continue
                seen_image_pairs.add((min(j1, j2), max(j1, j2)))
                p = overlap_pattern(z1, c1, z2, c2)
                counts[p] += 1
                nf1 = nf_prev.nf_set(loop - 1, j1)
                nf2 = nf_prev.nf_set(loop - 1, j2)
                if set(nf1) == set(nf2) and len(nf1) == 1:
                    d = nf1[0][0]
                    depth_hist[p][d] = depth_hist[p].get(d, 0) + 1
                else:
                    nonjoinable.append(
                        {"loop": loop, "index": i, "faces": [
                            [z1, list(c1), j1], [z2, list(c2), j2]],
                         "nf1": sorted(nf1), "nf2": sorted(nf2)})
                if len(witnesses[p]) < 3:
                    witnesses[p].append(
                        {"index": i, "z1": z1, "cycle1": list(c1), "j1": j1,
                         "z2": z2, "cycle2": list(c2), "j2": j2})
        image_pairs += len(seen_image_pairs)
    return shard_no, {"counts": counts, "depth_hist": depth_hist,
                      "image_pairs": image_pairs,
                      "nonjoinable": nonjoinable, "witnesses": witnesses}


def critical_pairs(loop, out_dir, data_dir=None, processes=1, engine=None,
                   target_fgraphs=25_000):
    """WS-B.3 for one loop: classify all divergent face pairs. Requires the
    WS-A store in out_dir (divergence mask + memoized lower-loop NF)."""
    import numpy as np
    import pyarrow.parquet as pq

    from .symmetry import set_engine

    if engine:
        set_engine(engine)
    t = pq.read_table(nf_path(out_dir, loop), columns=["n_admissible"])
    divergent = t.column("n_admissible").to_numpy() >= 2
    nf_prev = load_nf(out_dir, range(1, loop))
    index_prev = digest_index(loop - 1, data_dir, processes)
    counts, offsets = row_index(loop, data_dir)
    shards = plan_shards(counts, offsets, target_fgraphs)
    _PAR.update(loop=loop, offsets=offsets, data_dir=data_dir,
                index_prev=index_prev, nf_prev=nf_prev, divergent=divergent)
    jobs = list(enumerate(shards))
    if processes > 1:
        with get_context("fork").Pool(processes) as pool:
            results = dict(pool.imap_unordered(_cp_shard, jobs))
    else:
        results = dict(map(_cp_shard, jobs))
    agg = {"loop": loop,
           "divergent_graphs": int(divergent.sum()),
           "image_pairs": sum(r["image_pairs"] for r in results.values()),
           "counts": {p: sum(r["counts"][p] for r in results.values())
                      for p in PATTERNS},
           "depth_hist": {}, "nonjoinable": [], "witnesses": {}}
    for p in PATTERNS:
        hist = {}
        for r in results.values():
            for d, c in r["depth_hist"][p].items():
                hist[d] = hist.get(d, 0) + c
        agg["depth_hist"][p] = dict(sorted(hist.items()))
        w = []
        for r in results.values():
            w.extend(r["witnesses"][p])
        agg["witnesses"][p] = w[:3]
    for r in results.values():
        agg["nonjoinable"].extend(r["nonjoinable"])
    return agg


# --------------------------------------------------------------------------
# streaming direct square-equation generation (M-R0: the 11->10 baseline)
# --------------------------------------------------------------------------

# equation id = global index * stride + move ordinal: globally unique and
# index-ascending across shards with no renumbering pass. A center carries
# up to 3 pairings and a graph at most n centers, so deduped moves per graph
# are far below the stride (asserted per graph).
MOVE_ID_STRIDE = 64


def _sq_shard(job):
    """One shard of streaming square-equation generation.

    Writes shard_<no>.parquet in the standard equation-store schema
    (equation, image_digest, side, index, num, den — the same as
    equations.write_equations and the out-of-core sharded stores): one
    'lhs' row per deduped move with coefficient 1, one 'rhs' row iff the
    move is admissible; no rhs row = forced zero. Substitution is validated
    inline (c_i == c_j, or c_i == 0). image_digest is the transient
    engine-scoped image digest of this run.
    """
    shard_no, shard = job
    t0 = time.time()
    cols = {k: [] for k in ("equation", "image_digest", "side", "index",
                            "num", "den")}

    def emit(eid, digest, side, idx):
        cols["equation"].append(eid)
        cols["image_digest"].append(digest)
        cols["side"].append(side)
        cols["index"].append(idx)
        cols["num"].append(1)
        cols["den"].append(1)

    coeffs_prev = _PAR["coeffs_prev"]
    n_graphs = n_faces_tot = n_eqs = n_zero = fixed = zeroed = 0
    failures, k0 = [], []
    for i, fg, coeff in iter_shard_fgraphs(
            _PAR["loop"], shard, _PAR["offsets"], _PAR["data_dir"]):
        n_graphs += 1
        n_faces, moves = analyze_fgraph(fg, _PAR["index_prev"])
        n_faces_tot += n_faces
        if len(moves) >= MOVE_ID_STRIDE:
            raise AssertionError(f"graph {i}: {len(moves)} deduped moves "
                                 f">= stride {MOVE_ID_STRIDE}")
        if moves:
            fixed += 1
        has_zero = False
        for m, (d, j, flag) in enumerate(moves):
            eid = i * MOVE_ID_STRIDE + m
            n_eqs += 1
            emit(eid, d.hex(), "lhs", i)
            if flag == FLAG_FGRAPH and j is None:
                k0.append({"index": i, "digest": d.hex()})
            if j is not None:
                emit(eid, d.hex(), "rhs", j)
                if coeff != coeffs_prev[j]:
                    failures.append({"index": i, "rhs": j, "c_L": str(coeff),
                                     "c_Lm1": str(coeffs_prev[j])})
            else:
                n_zero += 1
                has_zero = True
                if coeff != 0:
                    failures.append({"index": i, "rhs": None,
                                     "c_L": str(coeff)})
        zeroed += has_zero

    import pyarrow as pa
    import pyarrow.parquet as pq

    types = {"equation": pa.int64(), "image_digest": pa.string(),
             "side": pa.string(), "index": pa.int64(),
             "num": pa.int64(), "den": pa.int64()}
    pq.write_table(
        pa.table({k: pa.array(v, types[k]) for k, v in cols.items()}),
        Path(_PAR["store_dir"]) / f"shard_{shard_no:06d}.parquet")
    return shard_no, {"n_graphs": n_graphs, "n_faces": n_faces_tot,
                      "n_eqs": n_eqs, "n_zero_eqs": n_zero,
                      "fixed": fixed, "zeroed": zeroed,
                      "failures": failures, "k0": k0,
                      "elapsed_s": time.time() - t0}


def gen_square_pair(loop, store_dir, data_dir=None, processes=1, engine=None,
                    target_fgraphs=25_000, progress=False):
    """Streaming direct square-rule system for one pair loop -> loop-1.

    Writes a sharded standard-schema equation store into store_dir (the
    cusp_11_10/ convention; shard order = global index order) and returns
    the run summary. Never loads the upper loop into RAM.
    """
    from .outofcore import loop_coeffs
    from .symmetry import set_engine

    if engine:
        set_engine(engine)
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    # a rerun with different sharding (or after an interrupted run) must not
    # mix stale shards into the store — read_square_store consumes every
    # shard present
    for p in store_dir.glob("shard_*.parquet"):
        p.unlink()
    t0 = time.time()
    index_prev = digest_index(loop - 1, data_dir, processes)
    coeffs_prev = loop_coeffs(loop - 1, data_dir)
    t_prep = time.time() - t0

    counts, offsets = row_index(loop, data_dir)
    shards = plan_shards(counts, offsets, target_fgraphs)
    _PAR.update(loop=loop, offsets=offsets, data_dir=data_dir,
                index_prev=index_prev, coeffs_prev=coeffs_prev,
                store_dir=str(store_dir))

    t1 = time.time()
    jobs = list(enumerate(shards))
    summaries = {}
    if processes > 1:
        with get_context("fork").Pool(processes) as pool:
            for shard_no, s in pool.imap_unordered(_sq_shard, jobs):
                summaries[shard_no] = s
                if progress and (len(summaries) % 20 == 0
                                 or len(summaries) == len(jobs)):
                    done = sum(x["n_graphs"] for x in summaries.values())
                    print(f"  {len(summaries)}/{len(jobs)} shards, "
                          f"{done} graphs, {time.time() - t1:.0f}s wall",
                          flush=True)
    else:
        for job in jobs:
            shard_no, s = _sq_shard(job)
            summaries[shard_no] = s
    t_pass = time.time() - t1

    def agg(k):
        return sum(s[k] for s in summaries.values())

    return {
        "pair": f"{loop}->{loop - 1}",
        "path": "streaming",
        "fgraphs": agg("n_graphs"),
        "one_loop_squares": agg("n_faces"),
        "square_equalities": agg("n_eqs"),
        "zero_equalities": agg("n_zero_eqs"),
        "coefficients_fixed": agg("fixed"),
        "coefficients_unfixed": agg("n_graphs") - agg("fixed"),
        "forced_zero": agg("zeroed"),
        "substitution_failures": [f for s in summaries.values()
                                  for f in s["failures"]],
        "k0_violations": [v for s in summaries.values() for v in s["k0"]],
        "n_shards": len(shards),
        "prep_s": round(t_prep, 2),
        "pass_wall_s": round(t_pass, 2),
        "pass_core_s": round(agg("elapsed_s"), 2),
        "ms_per_graph_core": round(1000 * agg("elapsed_s")
                                   / agg("n_graphs"), 3),
        "processes": processes,
    }


def read_square_store(store_dir):
    """Yield (equation_id, i, j_or_None) per equality of a sharded square
    store, streaming (the inverse of _sq_shard's writer, content-wise)."""
    import pyarrow.parquet as pq

    from .outofcore import store_shards

    cur = None
    for path in store_shards(store_dir):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches():
            for e, side, idx in zip(batch.column("equation").to_pylist(),
                                    batch.column("side").to_pylist(),
                                    batch.column("index").to_pylist()):
                if cur is not None and e != cur[0]:
                    yield cur
                    cur = None
                if cur is None:
                    if side != "lhs":
                        raise ValueError(f"equation {e}: rhs before lhs")
                    cur = (e, idx, None)
                elif side == "rhs":
                    cur = (cur[0], cur[1], idx)
    if cur is not None:
        yield cur


def _json_default(o):
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON-serializable: {o!r}")


def _current_engine():
    from . import symmetry

    return symmetry.ENGINE
