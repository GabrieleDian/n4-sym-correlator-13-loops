"""gpu_rewrite GR-12, after the verdict: the sampled conventions check the review asked for (evidence/review_gr12/
REVIEW.md, finding 5; UNGATED). A, A' and B never measure two conventions of GR12_PREREG.md section 2:
  label   the vertex letters are the nauty canonical labelling of the solid denominator alone;
  num     each numerator is the smallest image under the denominator's full automorphism group.
For a seeded sample of rows (--per-group rows from every row group), every f-graph of the row is relabelled by a random
permutation and sent through the writer's own map_one: its key must be the row's solid edge set packed as written
(label), and its numerator string the row's (num). Two negative controls, on the first sampled row that admits them:
the row's letters swapped by a transposition that is not an automorphism (label must fail), and a numerator replaced
by a larger image under Aut (num must fail).

    BOOTSTRAP_RULES_ENGINE=nauty python gr12_conv.py --file=<parquet> --out=<json> [--per-group=25] [--seed=12]
Exit 0 iff every sampled f-graph passes both and both controls are detected.
"""
import json
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gr12_export import LET, map_one, num_string, sha256_file, git_commit  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402
import spec_codec  # noqa: E402
from bootstrap_rules.fgraphs import parse_dial  # noqa: E402
from bootstrap_rules.graph import FGraph, fgraph_from_row  # noqa: E402
from bootstrap_rules.symmetry import graph_key_auts  # noqa: E402


def row_key(dial):
    e = parse_dial(dial)
    return spec_codec.pack(max(max(x) for x in e), [(x, 1) for x in e])


def relabelled(fg, rng):
    p = list(range(1, fg.n + 1))
    rng.shuffle(p)
    adj = {}
    for (i, j), m in fg.adj.items():
        a, b = p[i - 1], p[j - 1]
        adj[(a, b) if a < b else (b, a)] = m
    return fg.n, adj


def check_row(dial, nums, rng):
    """-> (label ok, [num ok per numerator])."""
    key = row_key(dial)
    lab, nok = True, []
    for num in nums:
        n, adj = relabelled(fgraph_from_row(dial, num), rng)
        r = map_one(n, adj)
        lab &= r[0] == "ok" and r[1] == key
        nok.append(r[0] == "ok" and r[2] == num)
    return lab, nok


def pairs_of(num):
    """A numerator string -> its letter pairs (a repeat for a power)."""
    if not num:
        return []
    f = num.split(",")
    return [(a, b) for a, ws in zip(f[0], f[1:]) for b in ws]


def permute_row(dial, nums, sig):
    """The row relabelled by sig (0-based: vertex v becomes sig[v])."""
    rot = dial.split(",")
    new = [None] * len(rot)
    for v, nb in enumerate(rot):
        new[sig[v]] = "".join(LET[sig[LET.index(c)]] for c in nb)
    return ",".join(new), [num_string(sorted(tuple(sorted((sig[LET.index(a)], sig[LET.index(b)])))
                                             for a, b in pairs_of(num))) for num in nums]


def control_label(dial, nums, rng):
    """A transposition of the row's letters that is not an automorphism of S -> its row must fail label."""
    E = set(parse_dial(dial))
    n = max(max(e) for e in E)
    for x in range(n):
        for y in range(x + 1, n):
            sig = list(range(n))
            sig[x], sig[y] = y, x
            if {tuple(sorted((sig[a - 1] + 1, sig[b - 1] + 1))) for a, b in E} == E:
                continue
            d2, n2 = permute_row(dial, nums, sig)
            lab, _ = check_row(d2, n2, rng)
            return {"swap": [LET[x], LET[y]], "detected": not lab}
    return None


def control_num(dial, nums, rng):
    """A numerator replaced by a larger image under Aut(S) -> that f-graph must fail num."""
    S = FGraph(max(max(e) for e in parse_dial(dial)), {e: 1 for e in parse_dial(dial)})
    auts = graph_key_auts(S)[3]
    for k, num in enumerate(nums):
        pr = [(LET.index(a), LET.index(b)) for a, b in pairs_of(num)]
        for s in auts:
            img = sorted(tuple(sorted((s[a], s[b]))) for a, b in pr)
            alt = num_string(img)
            if alt != num and alt not in nums:
                nn = list(nums)
                nn[k] = alt
                _, nok = check_row(dial, nn, rng)
                return {"numerator_index": k, "was": num, "now": alt, "detected": not nok[k]}
    return None


def main(argv):
    o = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    per, seed = int(o.get("per-group", 25)), int(o.get("seed", 12))
    rng = random.Random(seed)
    f = pq.ParquetFile(o["file"])
    cnt, bad, ctl = Counter(), [], {"label": None, "num": None}
    t0 = time.time()
    off = 0
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g).to_pydict()
        nr = len(t["Dial"])
        for i in sorted(rng.sample(range(nr), min(per, nr))):
            dial, nums = t["Dial"][i], t["Numerators"][i].split(";")
            lab, nok = check_row(dial, nums, rng)
            cnt["rows"] += 1
            cnt["fgraphs"] += len(nums)
            cnt["label_ok_rows"] += lab
            cnt["num_ok"] += sum(nok)
            if (not lab or not all(nok)) and len(bad) < 10:
                bad.append({"row": off + i, "label": lab, "num": nok})
            if ctl["label"] is None:
                ctl["label"] = control_label(dial, nums, rng)
            if ctl["num"] is None:
                ctl["num"] = control_num(dial, nums, rng)
        off += nr
    ok = (cnt["label_ok_rows"] == cnt["rows"] and cnt["num_ok"] == cnt["fgraphs"]
          and all(c is not None and c["detected"] for c in ctl.values()))
    rep = {"programme": "gpu_rewrite GR-12, the sampled conventions check (UNGATED)", "file": o["file"],
           "file_sha256": sha256_file(o["file"]), "commit": git_commit(), "seed": seed, "per_group": per,
           "row_groups": f.metadata.num_row_groups, "counts": dict(cnt), "failures": bad, "controls": ctl,
           "wall_s": round(time.time() - t0, 1), "ok": ok}
    with open(o["out"], "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
