#!/usr/bin/env python
"""Coverage: does a `P(L)` run's answer contain every nonzero graph? — the
REQUIRED post-run stage (W-8, `sweep_closure/POST_CAMPAIGN_PLAN.md` §3).

A `--no-truth` certification proves that the run's coefficients satisfy
the run's equations. It structurally cannot see a graph the run never
generated: the certified `P(12)` (job 24348070, SELF-CONSISTENT, 0
residual failures over 593,651,114 equations) missed 6 of the 35,503,735
nonzero coefficients — 2 DT-less (outside the cusp pipeline by
construction) and 4 that are NOT DT-less and whose mechanism is OPEN
(`loop12_campaign/notes.md`, 2026-09-01). Coverage is therefore a
measurement, taken by this script after every run at every order where
shipped data exists, and it is the acceptance instrument for any change
that touches what the pipeline generates (W-3, W-4).

What it counts, over the shipped loop-L data's NONZERO sector:

  n_fgraphs     nonzero (denominator, numerator) pairs — must reproduce
                the published count (PUBLISHED_NONZERO) or the scan is wrong
  n_distinct    distinct CANONICAL digests among them (0 isomorphic
                duplicates at every order 6–12, measured 2026-09-01)

and, against a run's emitted vector (`--emit`, the `--emit=` output of
`pipeline_prototype.py`: `digest_hex \\t status \\t value` per graph):

  dataset_nonzero_not_in_campaign          absent nonzero graphs, NOT DT-less
  dataset_nonzero_not_in_campaign_dtless   absent nonzero graphs, DT-less
                                           (no double-triangle orbit — a cusp
                                           pipeline cannot reach them; the
                                           triangle-closure step must)
  campaign_nonzero_not_in_dataset          graphs the run calls nonzero that
                                           the shipped data does not — worse
                                           than a miss
  emit_undetermined                        rows whose value is '?'

DT-lessness is decided STRUCTURALLY on each missing graph
(`highlight_orbits(fg, "double_triangle")` empty), not from a hard-coded
list; the known DT-less rows (`DTLESS`) are only cross-checked against it.

POSITIVE CONTROL (`--positive-control`, the project notes's rule for any
membership test): one nonzero dataset digest that the run DID emit is
removed from the emitted set and the diff is recomputed; the script fails
unless that graph is then reported missing. Without it, a
digest-convention mismatch makes "nothing is missing" true by
construction — the trap that cost a published mechanism on 2026-09-01.

The digest is `cert_digest(graph_key(fg)[0])` — the SAME convention the
pipeline keys `status`/`val` and its emit on.

Exit status: 0 iff the scan reproduces the published count, the positive
control (if requested) fired, no non-DT-less nonzero graph is missing and
nothing extra is claimed. DT-less misses do NOT fail it (they are the
mandated triangle-closure residue) but are always printed.

Usage:
  python scripts/nonzero_digest_census.py --loop=10 --procs=8 \\
      --emit=data/emit_L10_<tag>.tsv --positive-control \\
      [--out=PATH.json] [--artifact=scientific_log/loop13_programme/prototype_L10_<tag>.json]
Default output: scientific_log/loop12_campaign/evidence/nonzero_digest_census_L<loop>.json
(the location the L = 11/12 records already live at); `--artifact` also
merges the result into the run's own JSON under "coverage".
"""
import json
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scientific_log" / "loop12_campaign" / "evidence"

# published nonzero counts (dataset_audit/fgraph_counts.csv) — the scan
# must reproduce these exactly or the scan itself is wrong
PUBLISHED_NONZERO = {5: 3, 6: 26, 7: 127, 8: 1_060, 9: 10_525,
                     10: 136_433, 11: 2_048_262, 12: 35_503_735}

# known DT-less nonzero graphs (row, numerator index) — census 1,0,0,1,2 at
# L = 8..12 (`triangle_expansion/notes.md`); CROSS-CHECKED against the
# structural test below, never used in place of it
DTLESS = {8: [(0, 0)], 11: [(1, 0)], 12: [(4, 0), (6, 0)]}


def _digest_job(rows):
    """One chunk of rows -> [(digest_bytes, row_idx, num_idx)] for every
    NONZERO f-graph. Nothing is deduplicated here: the parent needs the
    multiplicity to tell a counting convention from missing graphs."""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.datasets import split_numerators

    out = []
    for row_idx, dial, coeff_str, nums_str in rows:
        nums = split_numerators(nums_str)
        assert len(nums) == len(coeff_str), \
            f"malformed row {row_idx}: numerator/coefficient mismatch"
        for k, (num, ch) in enumerate(zip(nums, coeff_str)):
            if Fraction(COEFF_DECODE[ch]) == 0:
                continue
            fg = fgraph_from_row(dial, num, keep_rotation=False)
            out.append((cert_digest(graph_key(fg)[0]), row_idx, k))
    return out


def _is_dtless(loop, row_idx, num_idx):
    """Structural DT-lessness of one dataset graph (re-read from the
    parquet: only ever called on the handful of missing graphs)."""
    from bootstrap_rules.datasets import iter_rows, split_numerators
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.highlights import highlight_orbits

    for i, (dial, _c, nums_str) in enumerate(iter_rows(loop)):
        if i == row_idx:
            fg = fgraph_from_row(dial, split_numerators(nums_str)[num_idx],
                                 keep_rotation=False)
            return not highlight_orbits(fg, "double_triangle")[1]
    raise IndexError(f"row {row_idx} not in loop {loop}")


def _diff(loop, first_seen, camp):
    """The coverage diff of a run's nonzero set against the dataset's."""
    missing = []
    for d, rk in first_seen.items():
        if d not in camp:
            missing.append({"digest": d.hex(), "row": rk[0], "num": rk[1],
                            "dtless": _is_dtless(loop, rk[0], rk[1])})
    missing.sort(key=lambda m: (m["row"], m["num"]))
    extra = sorted(d.hex() for d in camp if d not in first_seen)
    n_dt = sum(1 for m in missing if m["dtless"])
    return {
        "emit_nonzero": len(camp),
        "dataset_nonzero_not_in_campaign": len(missing) - n_dt,
        "dataset_nonzero_not_in_campaign_dtless": n_dt,
        "dataset_nonzero_not_in_campaign_total": len(missing),
        "campaign_nonzero_not_in_dataset": len(extra),
        "missing_list": missing[:200],
        "extra_list": extra[:200],
    }


def main(loop, procs, emit_path, out_path=None, artifact=None,
         positive_control=False):
    from bootstrap_rules.datasets import iter_rows

    t0 = time.time()

    def gen(size=64):
        buf = []
        for i, (dial, coeff_str, nums_str) in enumerate(iter_rows(loop)):
            buf.append((i, dial, coeff_str, nums_str))
            if len(buf) >= size:
                yield buf
                buf = []
        if buf:
            yield buf

    n_fgraphs = 0
    first_seen = {}          # digest -> (row, num) of its first occurrence
    dup_examples = []        # up to 20 (digest, first, repeat) pairs
    with Pool(procs) as pool:
        for chunk in pool.imap_unordered(_digest_job, gen(), chunksize=1):
            for d, r, k in chunk:
                n_fgraphs += 1
                prev = first_seen.get(d)
                if prev is None:
                    first_seen[d] = (r, k)
                elif len(dup_examples) < 20:
                    dup_examples.append(
                        {"digest": d.hex(), "first": prev, "repeat": (r, k)})
            if n_fgraphs % 2_000_000 < 5_000:
                print(f"  L={loop}: {n_fgraphs:,} nonzero f-graphs, "
                      f"{len(first_seen):,} distinct "
                      f"({time.time() - t0:.0f}s)",
                      file=sys.stderr, flush=True)

    res = {
        "loop": loop,
        "n_fgraphs": n_fgraphs,
        "n_distinct": len(first_seen),
        "published_nonzero": PUBLISHED_NONZERO.get(loop),
        "reproduces_published": n_fgraphs == PUBLISHED_NONZERO.get(loop),
        "n_isomorphic_duplicates": n_fgraphs - len(first_seen),
        "duplicate_examples": dup_examples,
        "emit": emit_path,
        "scan_s": round(time.time() - t0, 1),
    }
    ok = bool(res["reproduces_published"])

    if emit_path:
        camp = set()
        n_rows = n_undet = 0
        with open(emit_path) as fh:
            for line in fh:
                dh, _st, val = line.rstrip("\n").split("\t")
                n_rows += 1
                if val == "?":
                    n_undet += 1
                elif val != "0":
                    camp.add(bytes.fromhex(dh))
        diff = _diff(loop, first_seen, camp)
        diff["emit_rows"] = n_rows
        diff["emit_undetermined"] = n_undet
        # cross-check the known DT-less rows against the structural test
        known = {tuple(rk) for rk in DTLESS.get(loop, [])}
        found_dt = {(m["row"], m["num"]) for m in diff["missing_list"]
                    if m["dtless"]}
        diff["known_dtless_rows"] = sorted(known)
        diff["known_dtless_all_reported_dtless"] = known <= found_dt
        res["campaign"] = diff
        if diff["dataset_nonzero_not_in_campaign"] or \
                diff["campaign_nonzero_not_in_dataset"] or n_undet:
            ok = False
        if positive_control:
            # remove one emitted, non-DT-less nonzero dataset graph and
            # demand that the diff names it
            present = sorted(d for d in first_seen if d in camp)
            # the victim must be NON-DT-less, so the control exercises the
            # path the gate fails on (review round 1, LOW): the first
            # overlap digest that is not DT-less
            victim = None
            for cand in present[:50]:
                rk = first_seen[cand]
                if not _is_dtless(loop, rk[0], rk[1]):
                    victim = cand
                    break
            if victim is None:
                res["positive_control"] = {"detected": False,
                                           "reason": "no non-DT-less overlap"}
                ok = False
            else:
                dd = _diff(loop, first_seen, camp - {victim})
                named = [m for m in dd["missing_list"]
                         if m["digest"] == victim.hex()]
                detected = (len(named) == 1
                            and dd["dataset_nonzero_not_in_campaign_total"]
                            == diff["dataset_nonzero_not_in_campaign_total"]
                            + 1)
                res["positive_control"] = {
                    "digest": victim.hex(),
                    "row": first_seen[victim][0],
                    "num": first_seen[victim][1],
                    "dtless": named[0]["dtless"] if named else None,
                    "victim_forced_non_dtless": True,
                    "missing_before": diff[
                        "dataset_nonzero_not_in_campaign_total"],
                    "missing_after": dd[
                        "dataset_nonzero_not_in_campaign_total"],
                    "detected": detected}
                if not detected:
                    ok = False
    res["ok"] = ok
    res["wall_s"] = round(time.time() - t0, 1)

    out = Path(out_path) if out_path else \
        OUT / f"nonzero_digest_census_L{loop}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    if artifact:
        ap = Path(artifact)
        art = json.loads(ap.read_text())
        art["coverage"] = {k: v for k, v in res.items()
                           if k not in ("duplicate_examples",)}
        art["coverage"]["census_json"] = str(out)
        ap.write_text(json.dumps(art, indent=1))
    print(json.dumps({k: v for k, v in res.items()
                      if k != "duplicate_examples"}, indent=1))
    print(f"COVERAGE {'OK' if ok else 'FAIL'}: L={loop} "
          f"{n_fgraphs:,} nonzero, {len(first_seen):,} distinct"
          + (f"; missing non-DT-less "
             f"{res['campaign']['dataset_nonzero_not_in_campaign']}, "
             f"DT-less {res['campaign']['dataset_nonzero_not_in_campaign_dtless']}, "
             f"extra {res['campaign']['campaign_nonzero_not_in_dataset']}"
             if emit_path else "")
          + (f"; positive control "
             f"{'fired' if res['positive_control']['detected'] else 'DID NOT FIRE'}"
             if positive_control else "")
          + f" -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    loop = 12
    procs = 19
    emit = out = artifact = None
    pc = False
    for a in sys.argv[1:]:
        if a.startswith("--loop="):
            loop = int(a.split("=", 1)[1])
        elif a.startswith("--procs="):
            procs = int(a.split("=", 1)[1])
        elif a.startswith("--emit="):
            emit = a.split("=", 1)[1]
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
        elif a.startswith("--artifact="):
            artifact = a.split("=", 1)[1]
        elif a == "--positive-control":
            pc = True
        else:
            raise SystemExit(f"unknown argument {a!r}; see the docstring")
    sys.exit(main(loop, procs, emit, out, artifact, pc))
