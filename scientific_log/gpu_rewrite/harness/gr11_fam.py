"""gpu_rewrite GR-11 (GR11_PREREG.md): the free families' injection at L = 13, its control, and FV's place for them.

    python gr11_fam.py inject --family=<npz> --run=<adapted stopped run> --s=<s_large>,<s_small> --out-dir=<dir>
                              [--known-ok] [--procs=N]
    python gr11_fam.py check --family=<npz> --run=<final adapted run> --s=<s_large>,<s_small> --plrun=<plrun outdir>
                             --out=<json> [--expect-barrier-rows=N] [--mutate-x0]
    python gr11_fam.py synth --run=<adapted stopped run> --out=<npz> [--k=64] [--s-small=-7/4]

family.npz (GR-8k): per member its production digest (16 bytes), family (0 large, 1 small), x0 = x0n / x0d and
n = nn / nd. A member's value is v = x0 + s_f n, in exact fractions.

inject: v for every member, V = 2^16 v an int32 (else refused); the (digest, v) lines, in digest order, through
  gr8b_adapt.py inject, unchanged (the record from recs.seg through ident.bin) -> <dir>/late.bin. Every member must be
  exported as kind 1, an undetermined graph (--known-ok, the L = 11 control's flag: kind 0 too). Then late.bin itself is
  read back: n entries, entry i's V = the i-th line's, and its record's production digest, recomputed from the record's
  bytes (cert_digest(graph_key(fg))), = the i-th line's digest. <dir>/late_mut.bin: the same file with the small
  family's smallest-digest member at v + 1/4 (nfmut's mutant). <dir>/famS.json: the counts, the value histogram, the
  hashes.
check: every member's value in the final adapted run's registry, looked up by its production digest, = x0 + s n
  recomputed from family.npz (not from late.bin); the emit.bin rows valued at the injection's barrier (barriers.jsonl's
  "inj" line): their number (--expect-barrier-rows, default the member count) and the multiset of their values = the
  members' published values. --mutate-x0: the first member's x0 + 1/4 (G11-b's mutant: must FAIL). Exit 0 iff PASS.
synth: the L = 11 control's family (GR11_PREREG.md, the gate): the k nonzero graphs (kind 0) with the smallest digests
  of the adapted stopped run, family 1, n = 1, x0 = c - s_small (c the run's value), so that x0 + s_small n = c.
"""
import hashlib
import json
import mmap
import os
import struct
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, f"{ROOT}/src", f"{ROOT}/scripts", f"{ROOT}/scientific_log/gpu_feasibility/probes"]

REC = 192
ENTRY = REC + 4
IDROW = 37
EMIT = np.dtype([("idx", "<i8"), ("stat", "u1"), ("dropped", "u1"), ("known", "u1"), ("pad", "u1"), ("V", "<i4"),
                 ("born", "<i4"), ("valued", "<i4")])
assert EMIT.itemsize == 24
t0 = time.time()


class Refusal(Exception):
    pass


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", file=sys.stderr, flush=True)


def opts_of(argv):
    return dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def b2_file(p):
    h = hashlib.blake2b(digest_size=32)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def parse_s(s):
    a = s.split(",")
    if len(a) != 2:
        raise Refusal(f"--s={s}: want <s_large>,<s_small>")
    return {0: Fraction(a[0]), 1: Fraction(a[1])}


def load_family(path, s, mutate_x0=False):
    """-> (digests: list of 16-byte, fam: list, values: list of Fraction), in digest order"""
    z = np.load(path, allow_pickle=False)
    d = z["digest"]
    n = len(d)
    for k in ("fam", "x0n", "x0d", "nn", "nd"):
        if z[k].shape != (n,):
            raise Refusal(f"{path}: {k} has shape {z[k].shape}, not ({n},)")
    if d.shape != (n, 16) or d.dtype != np.uint8:
        raise Refusal(f"{path}: digest is {d.dtype} {d.shape}")
    dig = [bytes(r) for r in d]
    fam = [int(x) for x in z["fam"]]
    if set(fam) - {0, 1}:
        raise Refusal(f"{path}: a family label outside 0 / 1")
    if len(set(dig)) != n:
        raise Refusal(f"{path}: a digest twice")
    vals = []
    for i, (f, a, b, c, e) in enumerate(zip(fam, z["x0n"].tolist(), z["x0d"].tolist(), z["nn"].tolist(), z["nd"].tolist())):
        if b <= 0 or e <= 0:
            raise Refusal(f"{path}: member {i}: a denominator <= 0")
        x0 = Fraction(a, b) + (Fraction(1, 4) if mutate_x0 and i == 0 else 0)
        vals.append(x0 + s[f] * Fraction(c, e))
    order = sorted(range(n), key=lambda i: dig[i])
    return [dig[i] for i in order], [fam[i] for i in order], [vals[i] for i in order]


def to_V(v):
    x = v * 65536
    if x.denominator != 1 or not -2147483647 <= x.numerator <= 2147483647:
        raise Refusal(f"value {v} is not V = 2^16 v in int32")
    return x.numerator


def hist(vals, top=24):
    c = Counter(vals)
    return [[str(k), n] for k, n in sorted(c.items(), key=lambda t: (-t[1], t[0]))[:top]]


# ------------------------------------------------------------------ the digest of a record (production's)

def _digests(task):
    path, lo, hi = task
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    out = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for i in range(lo, hi):
            r = bytes(mm[16 + i * ENTRY:16 + i * ENTRY + REC])      # bytes: never a numpy slice (the uint8 trap)
            fg = nonmap_fg(r) if r[0] == 0 and r[1] == 0xFE else rec_to_fg(r)
            out.append(cert_digest(graph_key(fg)[0]))
            if r[0] == 0 and r[1] == 0xFE and out[-1] != r[2:18]:
                raise Refusal(f"entry {i}: a non-map record whose stored digest is not its recomputation")
        mm.close()
    return lo, out


def read_inj(path):
    with open(path, "rb") as f:
        b = f.read(16)
        if b[:8] != b"PLINJ001":
            raise Refusal(f"{path}: not PLINJ001")
        n = struct.unpack("<q", b[8:16])[0]
    if os.path.getsize(path) != 16 + n * ENTRY:
        raise Refusal(f"{path}: {os.path.getsize(path)} bytes for {n} entries")
    return n


# ------------------------------------------------------------------ inject

def cmd_inject(argv):
    o = opts_of(argv)
    s = parse_s(o["s"])
    out = o["out-dir"]
    os.makedirs(out, exist_ok=True)
    procs = int(o.get("procs", os.cpu_count() or 1))
    allowed = {1, 0} if "known-ok" in o else {1}
    dig, fam, vals = load_family(o["family"], s)
    n = len(dig)
    V = [to_V(v) for v in vals]
    log(f"family {o['family']}: {n:,} members (large {fam.count(0):,}, small {fam.count(1):,}); s_L = {s[0]}, s_S = {s[1]}")
    tsv = os.path.join(out, "inj_fam.tsv")
    with open(tsv, "w") as f:
        for d, v in zip(dig, vals):
            f.write(f"{d.hex()}\t{v}\n")
    cj = os.path.join(out, "inj_fam.closure.json")
    json.dump({"unknowns": {}, "note": "GR-11: no closure; every member is exported by the run"}, open(cj, "w"))
    late = os.path.join(out, "late.bin")
    rep = os.path.join(out, "inj_fam.report.json")
    with open(rep, "w") as fo:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "gr8b_adapt.py"), "inject", cj, tsv, o["run"], late],
                            stdout=fo).returncode
    if rc:
        raise Refusal(f"gr8b_adapt.py inject exited {rc}")
    last = None
    for ln in open(rep):
        if ln.startswith("{"):
            last = ln
    r = json.loads(last)
    if r["entries"] != n or len(r["report"]) != n:
        raise Refusal(f"gr8b_adapt.py inject wrote {r['entries']} entries, not {n}")
    kinds = Counter()
    for i, e in enumerate(r["report"]):
        if e["digest"] != dig[i].hex() or Fraction(e["value"]) != vals[i]:
            raise Refusal(f"report entry {i}: {e['digest']} {e['value']}, not {dig[i].hex()} {vals[i]}")
        src = e["record_from"]
        if not src.startswith("recs.seg slot ") or not src.endswith(")"):
            raise Refusal(f"{e['digest']}: its record comes from {src}, not from recs.seg")
        k = int(src.rsplit("(kind ", 1)[1][:-1])
        kinds[k] += 1
        if k not in allowed:
            raise Refusal(f"{e['digest']}: exported as kind {k}, not an undetermined graph (kind 1)")
    log(f"late.bin: {n:,} entries through gr8b_adapt.py inject, records from recs.seg (kinds {dict(kinds)})")
    # read late.bin back: the count, every V, every record's production digest recomputed
    if read_inj(late) != n:
        raise Refusal("late.bin's count")
    with open(late, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for i in range(n):
            if struct.unpack_from("<i", mm, 16 + i * ENTRY + REC)[0] != V[i]:
                raise Refusal(f"late.bin entry {i}: V differs")
        mm.close()
    import bootstrap_rules.symmetry as sy        # (imported before the fork: the workers inherit the engine)
    if sy.ENGINE != "nauty":
        raise Refusal(f"bootstrap_rules.symmetry.ENGINE = {sy.ENGINE!r}: run under BOOTSTRAP_RULES_ENGINE=nauty")
    import residue  # noqa: F401
    step = max(1, min(4096, n // (4 * procs) + 1))
    tasks = [(late, lo, min(lo + step, n)) for lo in range(0, n, step)]
    bad = []
    with get_context("fork").Pool(procs) as pool:
        for lo, ds in pool.imap_unordered(_digests, tasks):
            for j, d in enumerate(ds):
                if d != dig[lo + j]:
                    bad.append((lo + j, d.hex(), dig[lo + j].hex()))
    if bad:
        raise Refusal(f"{len(bad)} late.bin record(s) whose production digest is not the member's: {bad[:5]}")
    log(f"late.bin read back: {n:,} V equal, {n:,} production digests recomputed from the records equal")
    # the mutant: the small family's smallest-digest member at v + 1/4
    small = [i for i in range(n) if fam[i] == 1]
    if not small:
        raise Refusal("no small-family member for the mutant")
    j = small[0]
    mut = os.path.join(out, "late_mut.bin")
    with open(late, "rb") as f:
        b = bytearray(f.read())
    struct.pack_into("<i", b, 16 + j * ENTRY + REC, to_V(vals[j] + Fraction(1, 4)))
    with open(mut, "wb") as f:
        f.write(b)
    nz = Counter(fam[i] for i in range(n) if vals[i] != 0)
    res = {"programme": "gpu_rewrite GR-11 famS", "family": o["family"], "family_sha256": sha256_file(o["family"]),
           "run": o["run"], "s_large": str(s[0]), "s_small": str(s[1]), "known_ok": "known-ok" in o,
           "entries": n, "large": fam.count(0), "small": fam.count(1),
           "nonzero": {"large": nz[0], "small": nz[1], "all": nz[0] + nz[1]}, "zero": n - nz[0] - nz[1],
           "kinds": {str(k): c for k, c in sorted(kinds.items())}, "digests_recomputed_equal": n, "V_equal": n,
           "histogram": hist(vals),
           "late_bin": {"path": late, "bytes": os.path.getsize(late), "sha256": sha256_file(late), "blake2b256": b2_file(late)},
           "mutant": {"path": mut, "entry": j, "digest": dig[j].hex(), "value": str(vals[j]), "mutated": str(vals[j] + Fraction(1, 4)),
                      "sha256": sha256_file(mut), "blake2b256": b2_file(mut)},
           "tsv_sha256": sha256_file(tsv), "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(out, "famS.json"), "w"), indent=1)
    print(f"GR-11 famS: {n} entries ({res['nonzero']['all']} nonzero: large {nz[0]}, small {nz[1]}; zero {res['zero']}), "
          f"digests and V read back equal; late.bin {res['late_bin']['sha256']}; mutant at {dig[j].hex()} {vals[j]} -> "
          f"{vals[j] + Fraction(1, 4)}")
    return 0


# ------------------------------------------------------------------ check

def cmd_check(argv):
    o = opts_of(argv)
    s = parse_s(o["s"])
    import triangle_closure as tc
    dig, fam, vals = load_family(o["family"], s, mutate_x0="mutate-x0" in o)
    n = len(dig)
    cert, slices = tc.final_slices(o["run"])
    if cert is None:
        raise Refusal(f"{o['run']}: not a certified final run")
    reg = tc.Registry(slices)
    log(f"registry of {o['run']} ({cert['kind']}): {len(slices)} slices")
    mism, absent, unvalued = [], 0, 0
    for i, d in enumerate(dig):
        try:
            v = reg.value(d)
        except KeyError:
            absent += 1
            mism.append([d.hex(), "absent", str(vals[i])])
            continue
        if v is None:
            unvalued += 1
            mism.append([d.hex(), "unvalued", str(vals[i])])
        elif v != vals[i]:
            mism.append([d.hex(), str(v), str(vals[i])])
    log(f"registry: {n - len(mism):,} of {n:,} members equal to x0 + s n")
    # the emit rows valued at the injection's barrier
    inj = [json.loads(ln) for ln in open(os.path.join(o["plrun"], "barriers.jsonl")) if '"tag": "inj"' in ln]
    if len(inj) != 1:
        raise Refusal(f"barriers.jsonl: {len(inj)} injection lines")
    B = inj[0]["barrier"]
    em = np.memmap(os.path.join(o["plrun"], "emit.bin"), dtype=EMIT, mode="r")
    got = []
    for i in range(0, len(em), 1 << 24):
        blk = em[i:i + (1 << 24)]
        sel = np.ascontiguousarray(blk["valued"]) == np.int32(B)
        if sel.any():
            got.append(np.ascontiguousarray(blk["V"])[sel].copy())
    got = np.sort(np.concatenate(got)) if got else np.zeros(0, np.int32)
    want_rows = int(o.get("expect-barrier-rows", n))
    published = np.sort(np.array([to_V(v) for v in vals], dtype=np.int64)) if want_rows == n else None
    rows_ok = len(got) == want_rows
    multiset_ok = published is None or (rows_ok and bool((got.astype(np.int64) == published).all()))
    ok = not mism and rows_ok and multiset_ok
    res = {"programme": "gpu_rewrite GR-11 famcheck", "family": o["family"], "family_sha256": sha256_file(o["family"]),
           "run": o["run"], "certificate": cert["kind"], "s_large": str(s[0]), "s_small": str(s[1]),
           "mutate_x0": "mutate-x0" in o, "members": n, "equal": n - len(mism), "absent": absent, "unvalued": unvalued,
           "mismatches": len(mism), "mismatch_list": mism[:50], "inj_barrier": B, "barrier_rows": int(len(got)),
           "expect_barrier_rows": want_rows, "barrier_values_multiset_equal": multiset_ok if published is not None else None,
           "verdict": "PASS" if ok else "FAIL", "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(o["out"], "w"), indent=1)
    print(f"GR-11 famcheck: {res['equal']}/{n} members = x0 + s n in the final registry; {len(got)} emit rows at the "
          f"injection barrier {B} (expected {want_rows}), values {'= the members' if multiset_ok else 'DIFFER'} -> {res['verdict']}")
    return 0 if ok else 1


# ------------------------------------------------------------------ synth (the L = 11 control's family)

def cmd_synth(argv):
    o = opts_of(argv)
    import triangle_closure as tc
    k = int(o.get("k", 64))
    s_small = Fraction(o.get("s-small", "-7/4"))
    _, slices = tc.final_slices(o["run"])
    reg = tc.Registry(slices)
    raw = open(os.path.join(o["run"], "ident.bin"), "rb").read()
    dig, x0 = [], []
    for i in range(len(raw) // IDROW):
        r = raw[i * IDROW:(i + 1) * IDROW]
        if r[32] != 0:
            continue
        d = r[:16]
        c = reg.value(d)
        if not c:
            raise Refusal(f"{d.hex()}: kind 0 with value {c}")
        dig.append(d)
        x0.append(c - s_small)
        if len(dig) == k:
            break
    if len(dig) != k:
        raise Refusal(f"only {len(dig)} nonzero graphs")
    np.savez(o["out"], gid=np.full(k, -1, np.int64), digest=np.frombuffer(b"".join(dig), np.uint8).reshape(k, 16),
             fam=np.ones(k, np.uint8), tree=np.zeros(k, np.int64), x0n=np.array([x.numerator for x in x0], np.int64),
             x0d=np.array([x.denominator for x in x0], np.int64), nn=np.ones(k, np.int64), nd=np.ones(k, np.int64))
    out = o["out"] if o["out"].endswith(".npz") else o["out"] + ".npz"
    print(f"GR-11 synth: {k} nonzero graphs of {o['run']} as family 1, n = 1, x0 = c - ({s_small}) -> {out} "
          f"(sha256 {sha256_file(out)})")
    return 0


if __name__ == "__main__":
    cmds = {"inject": cmd_inject, "check": cmd_check, "synth": cmd_synth}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    try:
        sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
    except Refusal as e:
        print(f"gr11_fam: REFUSED -- {e}", flush=True)
        sys.exit(2)
