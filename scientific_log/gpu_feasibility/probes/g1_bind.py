"""gpu_feasibility G-1, review G-1 finding 1: bind EVERY record to its production digest and |Aut|.

For every 192-byte record of a loop (probes/g1_extract.py), the f-graph is rebuilt from the record alone (the
rotation's edges as solid +1, the dashed factors as -multiplicity) and run through the PRODUCTION key function
(`symmetry.graph_key` under BOOTSTRAP_RULES_ENGINE=nauty, then `canonical.cert_digest`). It must equal the packed
digest at the same index (`loop_<L>.dig`), and the production |Aut| must equal the map code's |Aut(f)| (the u16
pairs mapcanon_ref writes). So the record <-> digest binding is checked on the whole population, not on a sample, and
E3 is checked against the production engine as well as against nauty_batch.

    python g1_bind.py <L> --rec=loop_L.rec --dig=loop_L.dig --aut=ref_L.aut [--procs=8]
"""
import os
import sys
from multiprocessing import Pool

os.environ["BOOTSTRAP_RULES_ENGINE"] = "nauty"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/src")

import numpy as np  # noqa: E402

from bootstrap_rules.canonical import cert_digest  # noqa: E402
from bootstrap_rules.graph import FGraph  # noqa: E402
from bootstrap_rules.symmetry import ENGINE, graph_key  # noqa: E402

REC = 192
_A = {}


def _init(rec, dig, aut):
    _A["rec"] = np.memmap(rec, dtype=np.uint8, mode="r").reshape(-1, REC)
    _A["dig"] = np.memmap(dig, dtype=np.uint8, mode="r").reshape(-1, 16)
    _A["aut"] = np.memmap(aut, dtype=np.uint16, mode="r").reshape(-1, 2)


def fgraph(r):
    n, nd = int(r[0]), int(r[1])
    adj, off = {}, 24
    for v in range(n):
        for w in r[off:off + r[4 + v]]:
            if v < w:
                adj[(v + 1, int(w) + 1)] = 1
        off += r[4 + v]
    for k in range(nd):
        e = (int(r[132 + 2 * k]) + 1, int(r[133 + 2 * k]) + 1)
        adj[e] = adj.get(e, 0) - 1
    return FGraph(n, adj)


def job(span):
    a, b = span
    bad_dig = bad_aut = 0
    first = []
    for i in range(a, b):
        cert, aut = graph_key(fgraph(_A["rec"][i]))
        d = cert_digest(cert) != bytes(_A["dig"][i])
        x = aut != int(_A["aut"][i, 1])
        bad_dig += d
        bad_aut += x
        if (d or x) and len(first) < 5:
            first.append(i)
    return bad_dig, bad_aut, first


def main():
    L = int(sys.argv[1])
    opt = dict(x[2:].split("=", 1) for x in sys.argv[2:] if x.startswith("--"))
    procs = int(opt.get("procs", 8))
    N = os.path.getsize(opt["rec"]) // REC
    assert os.path.getsize(opt["dig"]) == 16 * N and os.path.getsize(opt["aut"]) == 4 * N
    step = 2000
    spans = [(a, min(a + step, N)) for a in range(0, N, step)]
    bd = ba = 0
    first = []
    with Pool(procs, initializer=_init, initargs=(opt["rec"], opt["dig"], opt["aut"])) as p:
        for d, x, f in p.imap_unordered(job, spans, chunksize=4):
            bd += d
            ba += x
            first += f
    print(f"bind L={L} N={N:,} engine={ENGINE}: production digest != packed digest: {bd} | production |Aut| != "
          f"map-code |Aut(f)|: {ba} -> {'PASS' if bd == 0 and ba == 0 else 'FAIL'}"
          + (f" (first: {sorted(first)[:5]})" if first else ""), flush=True)


if __name__ == "__main__":
    main()
