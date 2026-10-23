"""WS-D: parallel + out-of-core rule generation (PLAN.md §5).

Map-reduce shape, covering both rules and both sides, replacing the in-RAM
image-keyed dicts of ``rules/cusp.py`` / ``rules/triangle.py``:

- **Index prepass** (:func:`row_index`): per-row numerator counts + prefix
  sums fix the global f-graph numbering (row-major, identical to
  ``datasets.load_loop``) so shards agree on indices without communication.
- **Map** (:func:`map_shard`): one task parses a row range, runs highlights +
  surgery, and emits flat records ``(digest, index, num, den, flag)`` to a
  per-shard parquet spill, sorted by digest. Per-task RAM is O(shard).
  Families: cusp LHS pinches, cusp RHS highlights, triangle T-shrinks,
  triangle E-collapses. Heavy rows can be split by numerator range.
- **Reduce** (:func:`reduce_pair`): streaming k-way merge of the sorted
  spills keyed on digest; joins LHS against RHS, applies the strict
  unmatched-image classification once per unique image (flags computed
  map-side), and writes a sharded equation store sorted by digest —
  deterministic regardless of sharding.

The single-node degenerate mode (:func:`generate_pair`) runs shards as local
processes with spills on a scratch directory — the same code path T1 uses;
SLURM array jobs call :func:`map_shard` / :func:`reduce_pair` directly.

Spill record flags classify the *image* (cusp LHS family only):
  0 = simple, connected, planar (must match the lower-loop dataset)
  1 = double pole; 2 = disconnected; 3 = non-planar        (RHS forced 0)
Records are exact: num/den are the tiny-integer rational coefficient parts.
"""

import heapq
import os
from fractions import Fraction
from pathlib import Path

from .canonical import cert_digest
from .datasets import iter_rows, split_numerators
from .fgraphs import COEFF_DECODE
from .graph import fgraph_from_row
from .highlights import RAW_FNS, highlight_orbits
from .pinch import collapse_edge, pinch_double_triangle, shrink_triangle

SPILL_SCHEMA = ("digest", "index", "num", "den", "flag")


# --------------------------------------------------------------------------
# index prepass
# --------------------------------------------------------------------------

def row_index(loop, data_dir=None):
    """Per-row numerator counts and global-index offsets for a loop.

    Returns (counts, offsets): f-graph (row r, numerator k) has global index
    offsets[r] + k. Cheap (reads one string column); cache at will.
    """
    counts = []
    for (nums_str,) in iter_rows(loop, data_dir, columns=("Numerators",)):
        counts.append(nums_str.count(";") + 1)
    offsets = [0] * (len(counts) + 1)
    for r, c in enumerate(counts):
        offsets[r + 1] = offsets[r] + c
    return counts, offsets


def loop_coeffs(loop, data_dir=None):
    """Shipped coefficients in global index order (no FGraph construction).

    Coefficient values are interned: the alphabet is tiny, so the list holds
    shared ``Fraction`` objects (8 B/entry instead of a fresh Fraction each —
    the difference between ~5 GB and tens of GB at loop 12)."""
    interned = {ch: Fraction(v) for ch, v in COEFF_DECODE.items()}
    out = []
    for (coeff_str,) in iter_rows(loop, data_dir, columns=("Coefficients",)):
        out.extend(interned[ch] for ch in coeff_str)
    return out


def store_shards(store_dir):
    """Shard files of a store in numeric shard order (a lexicographic sort
    breaks at shard 10000)."""
    return sorted(Path(store_dir).glob("shard_*.parquet"),
                  key=lambda p: int(p.stem.split("_")[1]))


# --------------------------------------------------------------------------
# map
# --------------------------------------------------------------------------

def _iter_shard_fgraphs(loop, row_lo, row_hi, offsets, data_dir=None,
                        num_lo=None, num_hi=None):
    """Yield (global_index, row, fg) for a row range.

    num_lo/num_hi restrict to a numerator slice — heavy-row splitting: a
    single loop-12 row carries up to 213 082 numerators, so oversized rows
    are split across map tasks by numerator range (row_hi must then be
    row_lo + 1)."""
    r = -1
    for dial, nums_str in iter_rows(
            loop, data_dir, columns=("Dial", "Numerators")):
        r += 1
        if r < row_lo:
            continue
        if r >= row_hi:
            break
        base = offsets[r]
        nums = split_numerators(nums_str)
        if num_lo is not None:
            nums = nums[num_lo:num_hi]
        for k, num in enumerate(nums, start=num_lo or 0):
            yield base + k, r, fgraph_from_row(dial, num)


def map_shard(loop, family, row_lo, row_hi, offsets, out_path, data_dir=None,
              num_lo=None, num_hi=None):
    """Run one map task; write a digest-sorted parquet spill.

    family: "cusp_lhs" | "cusp_rhs" | "tri_t" | "tri_e".
    Emits per record the *unaggregated* term of one highlight orbit:
      cusp_lhs: (image digest, i, aut(image^vee), |f^diamond|, image flag)
      cusp_rhs: (highlight digest, j, |f^vee|, 1, 0)
      tri_t / tri_e: (image digest, index, |M|, |f^tri|or|f^edge|, 0)
    num_lo/num_hi: numerator slice for heavy-row splitting (single row only).
    """
    kind, surgery = {
        "cusp_lhs": ("double_triangle", pinch_double_triangle),
        "cusp_rhs": ("cusp", None),
        "tri_t": ("triangle", shrink_triangle),
        "tri_e": ("edge", collapse_edge),
    }[family]
    raw_fn = RAW_FNS[kind]
    records = []
    flags = {}  # digest -> image classification (cusp_lhs only)
    last_row, raws = None, None
    for gi, row, fg in _iter_shard_fgraphs(loop, row_lo, row_hi, offsets,
                                           data_dir, num_lo, num_hi):
        if row != last_row:
            last_row, raws = row, raw_fn(fg)
        _, orbits = highlight_orbits(fg, kind, raws=raws)
        for o in orbits:
            if surgery is None:  # cusp RHS: the highlight itself is the key
                records.append((cert_digest(o.cert), gi, o.sym, 1, 0))
                continue
            img = surgery(fg, o.rep)
            d = cert_digest(img.cert)
            if family == "cusp_lhs" and d not in flags:
                if img.double_pole:
                    flags[d] = 1
                elif not img.connected:
                    flags[d] = 2
                elif not img.planar:
                    flags[d] = 3
                else:
                    flags[d] = 0
            records.append((d, gi, img.aut, o.sym, flags.get(d, 0)))
    records.sort()
    _write_spill(records, out_path)
    return len(records)


def _write_spill(records, out_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = list(zip(*records)) if records else [[], [], [], [], []]
    table = pa.table({
        "digest": pa.array(cols[0], pa.binary(16)),
        "index": pa.array(cols[1], pa.int64()),
        "num": pa.array(cols[2], pa.int64()),
        "den": pa.array(cols[3], pa.int64()),
        "flag": pa.array(cols[4], pa.int8()),
    })
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, row_group_size=1 << 20)


def _iter_spill(path):
    """Stream (digest, index, num, den, flag) tuples from a sorted spill.

    Batch size is kept small: the reduce merges hundreds of spill streams
    concurrently and each stream holds one decoded batch in RAM."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1 << 14):
        yield from zip(
            (d.as_py() for d in batch.column("digest")),
            batch.column("index").to_pylist(),
            batch.column("num").to_pylist(),
            batch.column("den").to_pylist(),
            batch.column("flag").to_pylist(),
        )


def _merged(paths):
    """K-way merge of sorted spill streams (sorted by digest, then index)."""
    return heapq.merge(*(_iter_spill(p) for p in paths))


def _groups(stream):
    """Group a digest-sorted record stream by digest."""
    cur, bucket = None, []
    for rec in stream:
        if rec[0] != cur:
            if bucket:
                yield cur, bucket
            cur, bucket = rec[0], []
        bucket.append(rec)
    if bucket:
        yield cur, bucket


# --------------------------------------------------------------------------
# reduce
# --------------------------------------------------------------------------

def reduce_pair(rule, lhs_spills, rhs_spills, out_dir, loop_lm1,
                shard_rows=2_000_000, strict=True):
    """Streaming reduce: join sorted LHS spills against sorted RHS spills.

    Writes ``out_dir/shard_%06d.parquet`` in the store's one-row-per-term
    layout (equation ids globally consecutive, digests ascending), so the
    result is byte-comparable to a re-sharded run and readable by
    ``read_store``. Returns summary stats.

    rule: "cusp" (RHS records are dataset highlight entries; unmatched LHS
    images must carry a nonzero flag unless loop_lm1 == 1 excuses
    non-planarity — flag 3 — never) or "triangle" (RHS terms are collapse
    coefficients scaled by 2; empty sides legitimate).
    """
    lhs_stream = _groups(_merged(lhs_spills))
    rhs_stream = _groups(_merged(rhs_spills))
    out = _StoreWriter(out_dir, shard_rows)
    stats = {"equations": 0, "zero_rhs": 0, "empty_lhs": 0, "lhs_terms": 0}

    lhs_item = next(lhs_stream, None)
    rhs_item = next(rhs_stream, None)
    while lhs_item or rhs_item:
        if rhs_item is None or (lhs_item and lhs_item[0] < rhs_item[0]):
            d, lhs_bucket = lhs_item
            rhs_bucket = None
            lhs_item = next(lhs_stream, None)
        elif lhs_item is None or rhs_item[0] < lhs_item[0]:
            d, rhs_bucket = rhs_item
            lhs_bucket = None
            rhs_item = next(rhs_stream, None)
        else:
            d, lhs_bucket, rhs_bucket = lhs_item[0], lhs_item[1], rhs_item[1]
            lhs_item = next(lhs_stream, None)
            rhs_item = next(rhs_stream, None)

        terms = {}
        for _, i, num, den, _ in lhs_bucket or ():
            terms[i] = terms.get(i, Fraction(0)) + Fraction(num, den)

        if rule == "cusp":
            if rhs_bucket is not None and len(rhs_bucket) > 1:
                raise AssertionError(
                    f"cusp-highlight cert collision on digest {d.hex()}"
                )
            if strict and lhs_bucket:
                flag = lhs_bucket[0][4]
                if rhs_bucket is not None and flag == 1:
                    raise AssertionError(
                        "double-pole image matched a dataset cusp")
                if rhs_bucket is not None and flag == 0:
                    if any(n != rhs_bucket[0][2] for _, _, n, _, _ in lhs_bucket):
                        raise AssertionError(
                            f"|f^vee| mismatch on digest {d.hex()}")
                if rhs_bucket is None and (
                        flag == 0 or (flag == 3 and loop_lm1 == 1)):
                    raise AssertionError(
                        "simple connected image not found in the lower-loop "
                        f"dataset (loop {loop_lm1}); dataset incomplete or "
                        "pinch wrong")
            rhs_terms = None if rhs_bucket is None else rhs_bucket[0][1]
            out.write_cusp(d, terms, rhs_terms)
            stats["zero_rhs"] += rhs_bucket is None
            stats["empty_lhs"] += not terms
        else:
            rhs_terms = {}
            for _, j, num, den, _ in rhs_bucket or ():
                rhs_terms[j] = rhs_terms.get(j, Fraction(0)) + \
                    2 * Fraction(num, den)
            out.write_triangle(d, terms, rhs_terms)
        stats["equations"] += 1
        stats["lhs_terms"] += len(terms)
    out.close()
    return stats


class _StoreWriter:
    """Sharded one-row-per-term store writer (same layout as equations.py)."""

    def __init__(self, out_dir, shard_rows):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for old in self.out_dir.glob("shard_*.parquet"):
            old.unlink()
        self.shard_rows = shard_rows
        self.eq_id = 0
        self.shard_id = 0
        self._reset()

    def _reset(self):
        self.rows = {k: [] for k in
                     ("equation", "image_digest", "side", "index", "num", "den")}

    def _row(self, digest, side, idx, num, den):
        r = self.rows
        r["equation"].append(self.eq_id)
        r["image_digest"].append(digest.hex())
        r["side"].append(side)
        r["index"].append(idx)
        r["num"].append(num)
        r["den"].append(den)

    def write_cusp(self, digest, lhs, rhs_index):
        for i, c in sorted(lhs.items()):
            self._row(digest, "lhs", i, c.numerator, c.denominator)
        if rhs_index is not None:
            self._row(digest, "rhs", rhs_index, 1, 1)
        self._advance()

    def write_triangle(self, digest, lhs, rhs):
        for i, c in sorted(lhs.items()):
            self._row(digest, "lhs", i, c.numerator, c.denominator)
        for j, c in sorted(rhs.items()):
            self._row(digest, "rhs", j, c.numerator, c.denominator)
        self._advance()

    def _advance(self):
        self.eq_id += 1
        if len(self.rows["equation"]) >= self.shard_rows:
            self._flush()

    def _flush(self):
        if not self.rows["equation"]:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({
            "equation": pa.array(self.rows["equation"], pa.int64()),
            "image_digest": pa.array(self.rows["image_digest"], pa.string()),
            "side": pa.array(self.rows["side"], pa.string()),
            "index": pa.array(self.rows["index"], pa.int64()),
            "num": pa.array(self.rows["num"], pa.int64()),
            "den": pa.array(self.rows["den"], pa.int64()),
        })
        pq.write_table(
            table, self.out_dir / f"shard_{self.shard_id:06d}.parquet")
        self.shard_id += 1
        self._reset()

    def close(self):
        self._flush()


# --------------------------------------------------------------------------
# single-node degenerate mode
# --------------------------------------------------------------------------

def plan_shards(counts, offsets, target_fgraphs=25_000):
    """Row-count-balanced shards holding roughly ``target_fgraphs`` f-graphs.

    Returns (row_lo, row_hi, num_lo, num_hi) tuples; num_lo/num_hi are None
    for ordinary contiguous row ranges. Rows heavier than the target become
    dedicated shards split by numerator range (the loop-12 heavy tail runs
    to 213 082 numerators in one row — an unsplit 2 h straggler otherwise).
    """
    shards = []
    lo = 0
    acc = 0

    def close(upto):
        nonlocal lo, acc
        if lo < upto:
            shards.append((lo, upto, None, None))
        lo, acc = upto, 0

    for r, c in enumerate(counts):
        if c > target_fgraphs:  # heavy row: own shards, numerator-sliced
            close(r)
            for k in range(0, c, target_fgraphs):
                shards.append((r, r + 1, k, min(k + target_fgraphs, c)))
            lo = r + 1
            continue
        acc += c
        if acc >= target_fgraphs:
            close(r + 1)
    close(len(counts))
    return shards


def _map_worker(args):
    loop, family, lo, hi, nlo, nhi, offsets, out_path, data_dir, engine = args
    if engine:
        from . import symmetry

        symmetry.set_engine(engine)
    n = map_shard(loop, family, lo, hi, offsets, out_path, data_dir,
                  num_lo=nlo, num_hi=nhi)
    return out_path, n


def generate_pair(rule, L, spill_dir, out_dir, data_dir=None, processes=None,
                  target_fgraphs=25_000, engine=None, progress=True):
    """Full single-node out-of-core generation of one pair's system."""
    from multiprocessing import Pool

    spill_dir = Path(spill_dir)
    families = (("cusp_lhs", L), ("cusp_rhs", L - 1)) if rule == "cusp" \
        else (("tri_t", L), ("tri_e", L - 1))
    jobs = []
    spills = {fam: [] for fam, _ in families}
    for fam, loop in families:
        counts, offsets = row_index(loop, data_dir)
        for s, (lo, hi, nlo, nhi) in enumerate(
                plan_shards(counts, offsets, target_fgraphs)):
            out_path = spill_dir / f"{rule}_{L}_{fam}_{s:05d}.parquet"
            spills[fam].append(out_path)
            jobs.append((loop, fam, lo, hi, nlo, nhi, offsets, out_path,
                         data_dir, engine))
    if progress:
        print(f"{rule} {L}->{L - 1}: {len(jobs)} map tasks", flush=True)
    with Pool(processes) as pool:
        for k, (path, n) in enumerate(pool.imap_unordered(_map_worker, jobs)):
            if progress and (k + 1) % 10 == 0:
                print(f"  map {k + 1}/{len(jobs)}", flush=True)
    lhs_fam, rhs_fam = families[0][0], families[1][0]
    stats = reduce_pair(rule, spills[lhs_fam], spills[rhs_fam], out_dir,
                        loop_lm1=L - 1)
    if progress:
        print(f"  reduce: {stats}", flush=True)
    return stats


def read_store(store_dir, rule):
    """Read a sharded store back as a list of Equation (rule="cusp") or
    TriangleEquation (rule="triangle") — the two layouts share a schema, so
    the rule must be stated. Small pairs only (gates and tests); campaigns
    stream shards instead."""
    from .equations import read_equations
    from .rules.triangle import read_triangle_equations

    reader = read_equations if rule == "cusp" else read_triangle_equations
    out = []
    for p in store_shards(store_dir):
        out.extend(reader(p))
    return out
