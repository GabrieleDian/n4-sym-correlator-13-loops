"""Streaming, parallel DT-less (cusp-invisible) census for large loops.

Same predicate as scripts/scan_dtless.py (no raw double triangle at all)
but early-exit per graph and streamed from the parquet in row batches
through a worker pool, so L=11 (22.0M f-graphs) and L=12 (620.0M) run
without materializing the dataset. Context: DT-less graphs are the
cusp-generation carve-out (triangle_expansion/notes.md); census known
L<=10: exactly the loop-8 anti-prism.

Usage: python scripts/scan_dtless_par.py <L> [processes] [batch_rows]

Evidence -> scientific_log/triangle_expansion/evidence/dtless_census_L<L>.json
(hits recorded as (row_index, numerator_position) plus dial/numerator
strings -- stable identifiers independent of global indexing).
"""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootstrap_rules.datasets import iter_rows, split_numerators
from bootstrap_rules.graph import fgraph_from_row


def _census_task(task):
    """task = list of (row_index, dial, numerators_string)."""
    n = 0
    hits = []
    for r, dial, nums in task:
        for p, num in enumerate(split_numerators(nums)):
            fg = fgraph_from_row(dial, num)
            n += 1
            nbrs = {}
            for (a, b), m in fg.adj.items():
                if m > 0:
                    nbrs.setdefault(a, set()).add(b)
                    nbrs.setdefault(b, set()).add(a)
            for (a, b), m in fg.adj.items():
                if m > 0 and len(nbrs[a] & nbrs[b]) >= 2:
                    break
            else:
                hits.append((r, p, dial, num))
    return n, hits


def _tasks(L, batch_rows):
    buf = []
    for r, (dial, _, nums) in enumerate(iter_rows(L)):
        buf.append((r, dial, nums))
        if len(buf) >= batch_rows:
            yield buf
            buf = []
    if buf:
        yield buf


def main(L, procs, batch_rows):
    t0 = time.time()
    total = 0
    hits = []
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        for k, (n, h) in enumerate(pool.imap_unordered(
                _census_task, _tasks(L, batch_rows), chunksize=1)):
            total += n
            hits.extend(h)
            if (k + 1) % 50 == 0:
                print(f"  {total} graphs, {len(hits)} DT-less "
                      f"({time.time() - t0:.0f} s)", flush=True)
    wall = time.time() - t0
    hits.sort()
    print(f"L={L}: {total} f-graphs scanned in {wall:.0f} s "
          f"({procs} procs); DT-less: {len(hits)}", flush=True)
    for r, p, dial, num in hits[:20]:
        print(f"  DT-less at row {r} numerator {p}: dial={dial} num={num}")
    ev = Path(__file__).resolve().parents[1] / \
        "scientific_log/triangle_expansion/evidence"
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / f"dtless_census_L{L}.json", "w") as f:
        json.dump({"L": L, "n_graphs": total, "n_dtless": len(hits),
                   "hits": [{"row": r, "num_pos": p, "dial": d,
                             "numerator": nu}
                            for r, p, d, nu in hits],
                   "wall_s": round(wall, 1), "procs": procs}, f, indent=1)
    print(f"evidence -> {ev / f'dtless_census_L{L}.json'}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]),
         int(sys.argv[2]) if len(sys.argv) > 2 else 1,
         int(sys.argv[3]) if len(sys.argv) > 3 else 5000)
