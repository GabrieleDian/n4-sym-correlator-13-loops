#!/usr/bin/env python
"""The VALUE comparison of a run's emitted vector against the published
loop-L data (pipeline_completion C-4, the final check of a completed emit).

The W-8 census (`nonzero_digest_census.py`) measures COVERAGE -- which
nonzero graphs the run holds -- and a `--no-truth` certification proves
self-consistency; neither compares a VALUE with the published one. This
script does, over the published NONZERO sector, with the census's own digest
convention (`cert_digest(graph_key(fg)[0])`, `_digest_job`'s loop):

  compared          published nonzero graphs the emit holds with a value
  equal             ... whose value equals the published coefficient
  differ            ... whose value does not (listed, with row/numerator)
  missing           published nonzero graphs the emit lacks, holds as 0,
                    or holds as '?'
  extra_nonzero     emit nonzero graphs the published data does not hold
                    as nonzero

The published data is read HERE and nowhere upstream: this is the final
comparison, not an input.

  BOOTSTRAP_RULES_ENGINE=nauty python scripts/emit_vs_published.py --loop=<L> \\
      --emit=<emit.tsv> [--procs=<p>] [--out=<json>] [--expect-differ=<digest>:<value>,...]
Exit 0 iff missing and extra_nonzero are 0 and the differences are exactly those of --expect-differ=<digest>:<value>
(none by default), each with that emitted value.
"""
import json
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _job(rows):
    """One chunk of dataset rows -> [(digest, row, num, published value str)]
    for every NONZERO f-graph (the census's `_digest_job`, with the value)."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import split_numerators
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    out = []
    for row_idx, dial, coeff_str, nums_str in rows:
        nums = split_numerators(nums_str)
        assert len(nums) == len(coeff_str), f"malformed row {row_idx}"
        for k, (num, ch) in enumerate(zip(nums, coeff_str)):
            v = Fraction(COEFF_DECODE[ch])
            if v == 0:
                continue
            fg = fgraph_from_row(dial, num, keep_rotation=False)
            out.append((cert_digest(graph_key(fg)[0]), row_idx, k, str(v)))
    return out


def main(argv):
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    if set(opts) - {"loop", "emit", "procs", "out", "expect-differ"} or not {"loop", "emit"} <= set(opts):
        raise SystemExit(__doc__)
    from bootstrap_rules.datasets import iter_rows
    from nonzero_digest_census import PUBLISHED_NONZERO
    loop, procs = int(opts["loop"]), int(opts.get("procs", os.cpu_count() or 1))
    t0 = time.time()
    emit, seen_rows = {}, set()
    n_rows = 0
    with open(opts["emit"]) as fh:
        for ln in fh:
            h, _st, v = ln.rstrip("\n").split("\t")
            n_rows += 1
            d = bytes.fromhex(h)
            if d in seen_rows:                          # every row, zero ones too: one digest, one value
                raise SystemExit(f"{opts['emit']}: digest {h} emitted twice; refuse")
            seen_rows.add(d)
            if v != "0":
                emit[d] = v
    print(f"emit {opts['emit']}: {n_rows:,} rows, {len(emit):,} not zero ({time.time() - t0:.0f}s)", flush=True)

    def gen(size=64):
        buf = []
        for i, (dial, c, nums) in enumerate(iter_rows(loop)):
            buf.append((i, dial, c, nums))
            if len(buf) >= size:
                yield buf
                buf = []
        if buf:
            yield buf

    n_pub = equal = missing = 0
    differ, miss_list = [], []
    seen = set()
    with Pool(procs) as pool:
        for chunk in pool.imap_unordered(_job, gen(), chunksize=1):
            for d, r, k, pv in chunk:
                n_pub += 1
                seen.add(d)
                ev = emit.get(d)
                if ev is None:
                    missing += 1
                    if len(miss_list) < 200:
                        miss_list.append([d.hex(), r, k, pv])
                elif ev == "?":
                    missing += 1
                    if len(miss_list) < 200:
                        miss_list.append([d.hex(), r, k, pv, "?"])
                elif ev == pv or Fraction(ev) == Fraction(pv):
                    equal += 1
                else:
                    differ.append([d.hex(), r, k, pv, ev])
    extra = sorted(d.hex() for d, v in emit.items() if d not in seen and v != "?")
    res = {"loop": loop, "emit": opts["emit"], "emit_rows": n_rows,
           "published_nonzero": n_pub, "reproduces_published": n_pub == PUBLISHED_NONZERO.get(loop),
           "compared": equal + len(differ), "equal": equal, "differ": len(differ),
           "differ_list": differ[:200], "missing": missing, "missing_list": miss_list,
           "extra_nonzero": len(extra), "extra_list": extra[:200],
           "wall_s": round(time.time() - t0, 1)}
    # --expect-differ=<digest>:<value>[,...]: the differences listed, each with the emitted value, and no other (the
    # corrected twelve-loop coefficient, paper section 7: 1a4288ab...:25/8)
    want = {}
    for item in filter(None, opts.get("expect-differ", "").split(",")):
        h, v = item.split(":", 1)
        want[h] = Fraction(v)
    got = {x[0]: Fraction(x[4]) for x in differ}
    res["expected_differ"] = {h: str(v) for h, v in want.items()}
    ok = res["reproduces_published"] and got == want and not (missing or extra)
    if "out" in opts:
        with open(opts["out"], "w") as fh:
            json.dump(res, fh, indent=1)
    print(f"VALUES L={loop}: published nonzero {n_pub:,} (reproduces {res['reproduces_published']}); "
          f"equal {equal:,}, differ {len(differ)}, missing {missing}, extra nonzero {len(extra)} -> "
          f"{'OK' if ok else 'DIFFERENCES'}", flush=True)
    for x in differ[:20]:
        print(f"  differ: {x[0]} row {x[1]}:{x[2]} published {x[3]} emit {x[4]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
