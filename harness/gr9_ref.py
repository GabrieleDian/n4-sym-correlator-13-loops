"""gpu_rewrite GR-9 (GR9_PREREG.md): production's triangle rule in Python, the reference for the native `pltri`.

    python gr9_ref.py sample tri|edge <rec file> <start> <count> [stride]
        every triangle (edge) orbit of records start + k stride, k < count, one line per orbit:
        record index, image digest (hex), |Aut| of the image, sym, F1 -- tritest's format
    python gr9_ref.py table <g3 dir> --out=<tsv> [--override=<digest hex>:<value>] [--procs=N]
        the full site table of a loop L against loop L-1 (cur.rec / cur.val and prev.rec / prev.val, zero values
        skipped): every triangle orbit of every nonzero loop-L graph (known += aut / sym * v) and every edge orbit of
        every nonzero loop-(L-1) graph (rhs += 2 aut / sym * c), per site; one line per site, sorted by digest:
        digest, known, rhs, loop-L orbits, loop-(L-1) orbits; its sha256 and the violations (known != rhs) on stdout
    python gr9_ref.py l13 <export dir> <recs.seg> <family.bin> <prev g3 dir> --out=<prefix> [--procs=N]
        pltri's l13 mode in Python (development only; at L = 13 GR-8l is the reference): the nonzero graphs of nz.bin,
        the family members of family.bin, the loop-(L-1) graphs of prev.*; <prefix>.tsv (digest known rhs nL nLm1 B_L B_S
        X0 nF) and <prefix>.fam.tsv (GR-8l's: digest B_L B_S X0 known rhs nF), their sha256 and the classes on stdout
    python gr9_ref.py published <L> <row> <numerator>
        the published dataset's (data/f_graphs) f-graph at that row and numerator: its production digest and value (JSON)
    python gr9_ref.py devdata <g3 dir> <out dir> [--family-every=K] [--L=<loop>]
        synthetic development inputs over a g3 directory's records (blindness: the published values are never read):
        <out>/pub (cur.* / prev.*: the records linked, values from a hash) and <out>/l13 (export/, recs.seg, family.bin,
        prev.*: every K-th loop-L record a family member, the rest of the hashed nonzero values in nz.bin)

Production's functions (bootstrap_rules.highlights.highlight_orbits, pinch.shrink_triangle / collapse_edge,
canonical.cert_digest, unshrink.v_free_double_triangle) on FGraphs read from the records by harness/residue.py's
rec_to_fg / nonmap_fg. BOOTSTRAP_RULES_ENGINE=nauty.
"""
import hashlib
import json
import os
import struct
import sys
import time
from fractions import Fraction
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts", HERE, f"{ROOT}/harness/probes"]

REC = 192
t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", file=sys.stderr, flush=True)


def fg_of(r):
    """a record as production's FGraph; bytes first: a memmap slice would give numpy.uint8 vertex labels, which change
    the pickle of the graph's own certificate (not its images', whose vertices are relabelled with ints)"""
    from residue import nonmap_fg, rec_to_fg
    r = bytes(r)
    return nonmap_fg(r) if r[0] == 0 and r[1] == 0xFE else rec_to_fg(r)


def orbits_images(F, kind):
    """[(digest, img.aut, sym, F1)] for every orbit of `kind` (production's functions)"""
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.highlights import highlight_orbits
    from bootstrap_rules.pinch import collapse_edge, shrink_triangle
    from bootstrap_rules.unshrink import v_free_double_triangle
    _, orbits = highlight_orbits(F, "triangle" if kind == "tri" else "edge")
    out = []
    for o in orbits:
        img = shrink_triangle(F, o.rep) if kind == "tri" else collapse_edge(F, o.rep)
        out.append((cert_digest(img.cert), img.aut, int(o.sym), not v_free_double_triangle(img.fg, img.merged)))
    return out


def cmd_sample(argv):
    kind, path, start, count = argv[0], argv[1], int(argv[2]), int(argv[3])
    stride = int(argv[4]) if len(argv) > 4 else 1
    with open(path, "rb") as f:
        for i in range(start, start + count * stride, stride):
            f.seek(i * REC)
            r = f.read(REC)
            if len(r) < REC:
                break
            if r[0] == 0 and r[1] != 0xFE:
                continue
            for d, aut, sym, f1 in orbits_images(fg_of(r), kind):
                print(f"{i}\t{d.hex()}\t{aut}\t{sym}\t{1 if f1 else 0}")
    return 0


G = {}


def _work(task):
    side, lo, hi = task
    rec, val = G[side]
    acc = {}
    for i in range(lo, hi):
        V = val[i]
        if V == 0:
            continue
        c = Fraction(G["override"].get((side, i), V), 65536) if (side, i) in G["override"] else Fraction(V, 65536)
        F = fg_of(rec[i * REC:(i + 1) * REC])
        for d, aut, sym, _f1 in orbits_images(F, "tri" if side == "cur" else "edge"):
            w = Fraction(aut, sym) if side == "cur" else Fraction(2 * aut, sym)
            a = acc.get(d)
            if a is None:
                a = acc[d] = [Fraction(0), Fraction(0), 0, 0]
            if side == "cur":
                a[0] += w * c; a[2] += 1
            else:
                a[1] += w * c; a[3] += 1
    return acc


def cmd_table(argv):
    import numpy as np
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    g3 = argv[0]
    opts = dict(a[2:].split("=", 1) for a in argv[1:] if a.startswith("--") and "=" in a)
    procs = int(opts.get("procs", os.cpu_count() or 1))
    for side in ("cur", "prev"):
        rec = np.memmap(os.path.join(g3, f"{side}.rec"), dtype=np.uint8, mode="r")
        val = np.fromfile(os.path.join(g3, f"{side}.val"), dtype="<i4")
        if len(rec) != REC * len(val):
            raise SystemExit(f"refusal: {side}.rec / {side}.val disagree")
        G[side] = (rec, val.tolist())
    G["override"] = {}
    if "override" in opts:
        h, v = opts["override"].split(":")
        V = Fraction(v) * 65536
        if V.denominator != 1:
            raise SystemExit("refusal: the override is not dyadic at 2^16")
        rec, val = G["cur"]
        hit = [i for i in range(len(val)) if val[i] != 0 and cert_digest(graph_key(fg_of(rec[i * REC:(i + 1) * REC]))[0]).hex() == h]
        if len(hit) != 1:
            raise SystemExit(f"refusal: {len(hit)} nonzero loop-L records with digest {h}")
        G["override"][("cur", hit[0])] = int(V)
        log(f"override: record {hit[0]} ({h}) {Fraction(val[hit[0]], 65536)} -> {v}")
    tasks = []
    for side in ("cur", "prev"):
        n = len(G[side][1])
        step = max(1, n // (procs * 8))
        tasks += [(side, lo, min(n, lo + step)) for lo in range(0, n, step)]
    sites = {}
    with get_context("fork").Pool(procs) as pool:
        for acc in pool.imap_unordered(_work, tasks):
            for d, a in acc.items():
                s = sites.get(d)
                if s is None:
                    sites[d] = a
                else:
                    s[0] += a[0]; s[1] += a[1]; s[2] += a[2]; s[3] += a[3]
    h = hashlib.sha256()
    viol = 0
    with open(opts["out"], "w") as out:
        for d in sorted(sites):
            k, r, nl, nm = sites[d]
            line = f"{d.hex()}\t{k}\t{r}\t{nl}\t{nm}\n"
            h.update(line.encode()); out.write(line)
            viol += k != r
    res = {"sites": len(sites), "violations": viol, "table_sha256": h.hexdigest(), "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(res))
    return 0


def _work13(task):
    side, lo, hi = task
    acc = {}
    for i in range(lo, hi):
        if side == "prev":
            V = G["pval"][i]
            if V == 0:
                continue
            r = G["prec"][i * REC:(i + 1) * REC]
        else:
            slot, what = G["items"][i]
            r = G["recs"][slot * REC:(slot + 1) * REC]
        F = fg_of(r)
        for d, aut, sym, _f1 in orbits_images(F, "edge" if side == "prev" else "tri"):
            w = Fraction(aut, sym)
            a = acc.get(d)
            if a is None:
                a = acc[d] = [Fraction(0)] * 5 + [0] * 5
            if side == "prev":
                a[1] += 2 * w * Fraction(V, 65536); a[6] += 1
            elif what[0] == "v":
                a[0] += w * what[1]; a[5] += 1
            else:
                _, fam, x0, n = what
                a[2] += w * x0; a[7] += 1
                a[3 + fam] += w * n; a[8 + fam] += 1
    return acc


def cmd_l13(argv):
    import numpy as np
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    exp, recs, famf, g3 = args
    procs = int(opts.get("procs", os.cpu_count() or 1))
    nz = np.fromfile(os.path.join(exp, "nz.bin"), dtype=np.dtype([("h1", "<u8"), ("h2", "<u8"), ("V", "<i4"), ("slot", "<u4")]))
    fd = np.dtype([("slot", "<u4"), ("fam", "u1"), ("x0n", "<i8"), ("x0d", "<i8"), ("nn", "<i8"), ("nd", "<i8")])
    fm = np.fromfile(famf, dtype=fd)
    items = [(int(r["slot"]), ("v", Fraction(int(r["V"]), 65536))) for r in nz]
    items += [(int(r["slot"]), ("f", int(r["fam"]), Fraction(int(r["x0n"]), int(r["x0d"])), Fraction(int(r["nn"]), int(r["nd"]))))
              for r in fm]
    G["items"] = items
    G["recs"] = np.memmap(recs, dtype=np.uint8, mode="r")
    G["prec"] = np.memmap(os.path.join(g3, "prev.rec"), dtype=np.uint8, mode="r")
    G["pval"] = np.fromfile(os.path.join(g3, "prev.val"), dtype="<i4").tolist()
    tasks = []
    for side, n in (("cur", len(items)), ("prev", len(G["pval"]))):
        step = max(1, n // (procs * 8))
        tasks += [(side, lo, min(n, lo + step)) for lo in range(0, n, step)]
    sites = {}
    with get_context("fork").Pool(procs) as pool:
        for acc in pool.imap_unordered(_work13, tasks):
            for d, a in acc.items():
                s = sites.get(d)
                if s is None:
                    sites[d] = a
                else:
                    for k in range(10):
                        s[k] += a[k]
    ha, hf = hashlib.sha256(), hashlib.sha256()
    cls = {"sites": len(sites), "holds": 0, "nontrivial": 0, "violations": 0, "seeing": 0, "family_sites": 0}
    with open(opts["out"] + ".tsv", "w") as ta, open(opts["out"] + ".fam.tsv", "w") as tf:
        for d in sorted(sites):
            kn, rh, x0, bl, bs, nl, nm, nf = sites[d][:8]
            A = kn + x0 - rh
            if bl != 0 or bs != 0:
                cls["seeing"] += 1
            elif A != 0:
                cls["violations"] += 1
            else:
                cls["holds"] += 1
                cls["nontrivial"] += kn != 0 or x0 != 0 or rh != 0
            line = f"{d.hex()}\t{kn}\t{rh}\t{nl}\t{nm}\t{bl}\t{bs}\t{x0}\t{nf}\n"
            ha.update(line.encode()); ta.write(line)
            if nf:
                cls["family_sites"] += 1
                line = f"{d.hex()}\t{bl}\t{bs}\t{x0}\t{kn}\t{rh}\t{nf}\n"
                hf.update(line.encode()); tf.write(line)
    cls.update(table_sha256=ha.hexdigest(), family_table_sha256=hf.hexdigest(), wall_s=round(time.time() - t0, 1))
    print(json.dumps(cls))
    return 0


def cmd_published(argv):
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.datasets import iter_rows, split_numerators
    from bootstrap_rules.fgraphs import COEFF_DECODE
    from bootstrap_rules.graph import fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    L, row, k = int(argv[0]), int(argv[1]), int(argv[2])
    for i, (dial, c, nums) in enumerate(iter_rows(L)):
        if i == row:
            num = split_numerators(nums)[k]
            fg = fgraph_from_row(dial, num, keep_rotation=False)
            print(json.dumps({"loop": L, "row": row, "numerator": k, "digest": cert_digest(graph_key(fg)[0]).hex(),
                              "value": str(Fraction(COEFF_DECODE[c[k]]))}))
            return 0
    raise SystemExit(f"refusal: loop {L} has no row {row}")


def _hv(i, salt):
    h = (i * 2654435761 + salt) % 4001
    return 0 if h % 3 == 0 else (h - 2000) * 1024


def cmd_devdata(argv):
    import numpy as np
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    g3, out = args
    K = int(opts.get("family-every", 7))
    ncur = os.path.getsize(os.path.join(g3, "cur.rec")) // REC
    nprev = os.path.getsize(os.path.join(g3, "prev.rec")) // REC
    cv = np.array([_hv(i, 17) for i in range(ncur)], dtype="<i4")
    pv = np.array([_hv(i, 91) for i in range(nprev)], dtype="<i4")
    for sub in ("pub", "l13", "l13/export"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for side, v in (("cur", cv), ("prev", pv)):
        for sub in ("pub", "l13"):
            if sub == "l13" and side == "cur":
                continue
            dst = os.path.join(out, sub, f"{side}.rec")
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(os.path.join(g3, f"{side}.rec")), dst)
            v.tofile(os.path.join(out, sub, f"{side}.val"))
    dst = os.path.join(out, "l13", "recs.seg")
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(os.path.join(g3, "cur.rec")), dst)
    recs = np.memmap(os.path.join(g3, "cur.rec"), dtype=np.uint8, mode="r").reshape(-1, REC)
    empty = (recs[:, 0] == 0) & (recs[:, 1] != 0xFE)
    nzr, unr, famr = [], [], []
    for i in range(ncur):
        if empty[i]:
            continue
        if i % K == 0:
            unr.append(struct.pack("<QQI", i, 0, i))
            famr.append(struct.pack("<IBqqqq", i, (i // K) % 2, ((i * 7) % 9) - 4, 8, ((i * 5) % 5) - 2, 2))
        elif cv[i]:
            nzr.append(struct.pack("<QQiI", i, 0, int(cv[i]), i))
    files = {}
    for name, rows, w in (("nz.bin", nzr, 24), ("unknown.bin", unr, 20)):
        b = b"".join(rows)
        open(os.path.join(out, "l13", "export", name), "wb").write(b)
        files[name] = {"bytes": len(b), "blake2b256": hashlib.blake2b(b, digest_size=32).hexdigest(), "row": w}
    open(os.path.join(out, "l13", "family.bin"), "wb").write(b"".join(famr))
    rb = hashlib.blake2b(open(os.path.join(g3, "cur.rec"), "rb").read(ncur * REC), digest_size=16).hexdigest()
    L = int(opts.get("L", 13))
    fp = hashlib.blake2b(open(os.path.join(out, "l13", "prev.rec"), "rb").read()
                         + open(os.path.join(out, "l13", "prev.val"), "rb").read() + struct.pack("<i", L),
                         digest_size=16).hexdigest()
    json.dump({"format": "PLEXP02 (development, synthetic)", "L": L, "input_fingerprint": fp,
               "recs_seg": {"rows": ncur, "bytes": ncur * REC, "blake2b128": rb}, "files": files},
              open(os.path.join(out, "l13", "export", "export.json"), "w"))
    print(json.dumps({"cur": ncur, "prev": nprev, "nz": len(nzr), "family": len(famr), "cur_nonzero": int((cv != 0).sum()),
                      "prev_nonzero": int((pv != 0).sum())}))
    return 0


if __name__ == "__main__":
    cmds = {"sample": cmd_sample, "table": cmd_table, "l13": cmd_l13, "published": cmd_published, "devdata": cmd_devdata}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
