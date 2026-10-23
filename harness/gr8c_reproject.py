"""gpu_rewrite GR-8c (GR8C_PREREG.md, A'): the re-projection at the run's first stop (after r0) and the go / stop
decision.

    python gr8c_reproject.py --run=<plrun outdir stopped after barrier 1> --projected=<json> --bound=<GiB>
                             [--d0-records=<n> --d0-registered=<n>] --out=<json>
    python gr8c_reproject.py --run=... --ref-run=<a run of the same L> --bound=<GiB> ... --out=<json>

The projected steps: GR-8d2's projection json (`rows`: step, end13_GiB, peak13_GiB) for L = 13, or, with --ref-run, a
run of the same L read the same way (its barrier / special lines: anon at the end, anon high-water mark; the mechanics
test of the dry run). The factor is the run's measured anonymous memory at r0's end over the projected end of r0; every
projected peak is scaled by it. GO iff every scaled peak <= --bound and d0's counts equal the expected ones (when
given). Synthetic tests: --r0-anon-GiB=<x> replaces the measured r0 end.
"""
import json
import sys

GiB = 1024 ** 3


def lines(p):
    return [json.loads(x) for x in open(p)]


def ref_rows(run):
    """a measured run as projection rows: the barrier and special lines' anonymous end and high-water mark (GiB)"""
    rows = []
    for x in lines(f"{run}/chunks.jsonl"):
        if "tag" in x and "hwm_kb" in x and "anon_kb" in x:
            name = x["tag"] if x["tag"] not in ("setup",) else f"setup@{x['barrier']}"
            rows.append({"step": name, "end13_GiB": x["anon_kb"] * 1024 / GiB,
                         "peak13_GiB": max(x["anon_kb"], x.get("anon_hwm_kb", 0)) * 1024 / GiB})
    return rows


def main():
    o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    run, bound = o["run"], float(o["bound"])
    rows = ref_rows(o["ref-run"]) if "ref-run" in o else json.load(open(o["projected"]))["rows"]
    proj_r0 = next(r for r in rows if r["step"] == "r0")["end13_GiB"]
    cl = lines(f"{run}/chunks.jsonl")
    r0 = [x for x in cl if x.get("tag") == "r0" and "anon_kb" in x]
    meas_r0 = float(o["r0-anon-GiB"]) if "r0-anon-GiB" in o else (r0[-1]["anon_kb"] * 1024 / GiB if r0 else None)
    if meas_r0 is None:
        raise SystemExit("no r0 line in the run's chunks.jsonl")
    c = meas_r0 / proj_r0
    scaled = [{"step": r["step"], "projected_GiB": round(r["peak13_GiB"], 2), "scaled_GiB": round(r["peak13_GiB"] * c, 2)}
              for r in rows]
    top = max(scaled, key=lambda r: r["scaled_GiB"])
    d0 = next((x for x in lines(f"{run}/barriers.jsonl") if x.get("tag") == "d0"), None)
    d0_ok = True
    if "d0-records" in o:
        d0_ok = d0 is not None and d0["records"] == int(o["d0-records"]) and d0["new_graphs"] == int(o["d0-registered"])
    go = top["scaled_GiB"] <= bound and d0_ok
    res = {"run": run, "measured_r0_GiB": round(meas_r0, 3), "projected_r0_GiB": round(proj_r0, 3), "factor": round(c, 4),
           "bound_GiB": bound, "max_scaled": top, "d0": {k: d0[k] for k in ("records", "new_graphs")} if d0 else None,
           "d0_expected": {"records": int(o["d0-records"]), "new_graphs": int(o["d0-registered"])} if "d0-records" in o else None,
           "d0_ok": d0_ok, "decision": "GO" if go else "STOP", "rows": scaled}
    json.dump(res, open(o["out"], "w"), indent=1)
    print(f"re-projection: factor {c:.4f} (r0 measured {meas_r0:.3f} GiB / projected {proj_r0:.3f}); max scaled "
          f"{top['scaled_GiB']} GiB at {top['step']} (bound {bound}); d0 {'ok' if d0_ok else 'MISMATCH'} -> {res['decision']}")
    return 0 if go else 2


if __name__ == "__main__":
    sys.exit(main())
