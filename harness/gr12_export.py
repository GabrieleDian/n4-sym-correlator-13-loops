"""gpu_rewrite GR-12 (GR12_PREREG.md): a nonzero vector as f_graph_<L>.parquet, in loop 12's layout, and its checks.

    python gr12_export.py export --source=run:<run>[,dtless:<json>] | --source=pub:<L> --L=<L> --work=<dir>
                                 --out=<parquet> [--procs=N] [--label=<text>]
    python gr12_export.py verify --file=<parquet> --L=<L> --truth=run:<run>[,dtless:<json>] | --truth=pub:<L>
                                 --work=<dir> --out=<json> [--published-B] [--family=<npz> --s=<s_large>,<s_small>]
                                 [--expect-dtless=<hex>:<value>,...] [--expect-hist=<file>] [--procs=N]
    python gr12_export.py mutate --file=<parquet> --kind=<coef|drop|move|swap|mirror|ext|meta> --out=<parquet>

export runs three stages in <work>, each resumable by unit (a unit's json is written last, by rename; a rerun skips a
unit whose json is there and whose files match it):
  map     per f-graph (GR12_PREREG.md section 2): the solid denominator S canonically labelled (nauty, S alone), its
          canonical edge set as a compact spec (the key), the numerator's smallest image under the full Aut(S), the
          value's character -> one record in one of 256 buckets (by a hash of the key). Unit = a run slice, the DT-less
          file, or a published row group. Refusals: multi, value, alphabet.
  reduce  per bucket: per key, S rebuilt, solid_rotation (refusal nonplanar), image_is_3_connected (refusal
          not3conn), the dial (canonical letters, each list from its smallest letter, the smaller of the two mirrors);
          numerators sorted (a repeat: refusal repeat); the rows sorted by dial -> an Arrow IPC file.
  write   the 256 bucket files merged by dial into the parquet (pyarrow 25.0.0, zstd 1, dictionary on, 500,000 rows a
          row group, format 2.6), the footer key `gr12` a JSON object.
verify (checks A, A', B, E): the file read back through graph.fgraph_from_row and cert_digest(graph_key(.)[0]),
  every coefficient through COEFF_DECODE_ALL; the (digest, character) multiset against the truth (a run's emit.tsv
  `nonzero` lines plus the DT-less file's determined graphs, or the published nonzero f-graphs); every dial checked
  (Euler and darts, = solid_rotation up to the global mirror, the convention's string), the row and numerator order;
  --published-B: the multiset (abstract denominator, nonzero count) against the published rows; --family: famcheck
  (and famcheck_nul, the members whose digest ends in 0x00, reported apart: GR12_PREREG.md Amendment 3);
  --expect-dtless, --expect-hist: E. Exit 0 iff every check passes.
mutate: C's mutants, deterministic (the first eligible row).
"""
import hashlib
import heapq
import json
import mmap
import os
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, f"{ROOT}/src", f"{ROOT}/scripts"]

import spec_codec  # noqa: E402
from bootstrap_rules.fgraphs import (COEFF_DECODE_ALL, COEFF_DECODE_EXT, LETTER_TO_NODE,  # noqa: E402
                                     parse_dial, parse_rotation)

PROGRAMME = "gpu_rewrite GR-12 (GR12_PREREG.md)"
NB = 256                                   # buckets (map -> reduce) and digest prefixes (verify)
ROW_GROUP = 500_000
LET = "".join(sorted(LETTER_TO_NODE, key=LETTER_TO_NODE.get))     # a..q
CHAR_OF = {v: ch for ch, v in COEFF_DECODE_ALL.items()}
assert len(CHAR_OF) == len(COEFF_DECODE_ALL)
NONZERO_SENTENCE = "a numerator absent from this file is not known to be zero"
REC = np.dtype([("d", "S16"), ("c", "S1")])
if REC.itemsize != 17 or REC.fields["d"][1] != 0 or REC.fields["c"][1] != 16:
    raise RuntimeError(f"REC's layout is not digest 0..15, character 16: {REC.fields}")   # the raw slices below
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


def publish_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, path)


def git_commit():
    try:
        c = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
        return c + ("-dirty" if d else "")
    except OSError:
        return "unknown"


def parse_sources(s):
    """'run:<dir>,dtless:<json>' | 'pub:<L>' -> dict."""
    out = {}
    for part in s.split(","):
        k, v = part.split(":", 1)
        out[k] = v
    return out


# ------------------------------------------------------------------ the conventions (GR12_PREREG.md section 2)

def num_string(pairs):
    """Sorted 0-based pairs (v < w, a repeat for a power) -> the published numerator encoding."""
    by = defaultdict(list)
    for v, w in pairs:
        by[v].append(w)
    firsts = sorted(by)
    if not firsts:
        return ""
    return ",".join(["".join(LET[v] for v in firsts)] + ["".join(LET[w] for w in sorted(by[v])) for v in firsts])


def restart(nb):
    k = nb.index(min(nb))
    return nb[k:] + nb[:k]


def dial_strings(rot):
    """rot: per canonical vertex (0-based index) its clockwise neighbours (0-based) -> (dial, mirror's dial)."""
    d1 = ",".join("".join(LET[x] for x in restart(list(nb))) for nb in rot)
    d2 = ",".join("".join(LET[x] for x in restart(list(nb)[::-1])) for nb in rot)
    return d1, d2


def map_one(n, adj):
    """-> ('multi',) | ('ok', key, numerator string). adj: {(i, j) 1-based: m}."""
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.symmetry import graph_key_auts
    if any(m > 1 for m in adj.values()):
        return ("multi",)
    S = FGraph(n, {e: 1 for e, m in adj.items() if m > 0})
    cert, _aut, pos, auts = graph_key_auts(S)
    if cert[0] != n:
        raise Refusal(f"the solid graph's certificate has {cert[0]} vertices, not {n}")
    key = spec_codec.pack(n, [((a + 1, b + 1), 1) for a, b in cert[1]])
    numr = [(a - 1, b - 1) for (a, b), m in adj.items() if m < 0 for _ in range(-m)]
    best = None
    for s in auts:
        img = []
        for a, b in numr:
            x, y = pos[s[a]], pos[s[b]]
            img.append((x, y) if x < y else (y, x))
        img.sort()
        img = tuple(img)
        if best is None or img < best:
            best = img
    return ("ok", key, num_string(best))


def bucket_of(key):
    return hashlib.blake2b(key, digest_size=8).digest()[0]


def char_of_value(vs):
    v = Fraction(vs)
    return CHAR_OF.get(v), v


# ------------------------------------------------------------------ map

def map_chunk(args):
    """(kind, items) -> (bucket blobs, counts, cpu seconds). kind 'spec': (spec, value str); 'pub': (dial, num, char)."""
    kind, items = args
    from bootstrap_rules.graph import fgraph_from_row
    c0 = time.process_time()
    out = [bytearray() for _ in range(NB)]
    cnt = Counter()
    for it in items:
        if kind == "spec":
            spec, vs = it
            ch, v = char_of_value(vs)
            if v == 0:
                cnt["refused_value"] += 1
                continue
            if ch is None:
                cnt["refused_alphabet"] += 1
                continue
            n, adj = spec_codec.unpack(spec)
        else:
            dial, num, ch = it
            fg = fgraph_from_row(dial, num)
            n, adj = fg.n, fg.adj
        r = map_one(n, adj)
        if r[0] != "ok":
            cnt["refused_" + r[0]] += 1
            continue
        _, key, ns = r
        nb = ns.encode()
        if len(key) > 255 or len(nb) > 255:
            raise Refusal("a key or numerator longer than 255 bytes")
        out[bucket_of(key)] += bytes([len(key)]) + key + ch.encode() + bytes([len(nb)]) + nb
        cnt["mapped"] += 1
    return [bytes(b) for b in out], cnt, time.process_time() - c0


def run_slices(run):
    """The final slices of an adapted run, every file bound: CORE_CERTIFIED.json -> manifest.json -> the roles."""
    cc_path = os.path.join(run, "CORE_CERTIFIED.json")
    cc = json.load(open(cc_path))
    if cc.get("kind") != "CORE_CERTIFIED" or cc.get("reasons"):
        raise Refusal(f"{cc_path}: kind {cc.get('kind')}, reasons {cc.get('reasons')}")
    slices = []
    for o, fs in enumerate(cc["final_slices"]):
        d = fs["dir"]
        if os.path.realpath(os.path.dirname(d)) != os.path.realpath(os.path.join(run, "final")) or \
                os.path.basename(d) != f"owner{o:02d}":
            raise Refusal(f"final slice {o}: {d} is not {run}/final/owner{o:02d}")
        d = os.path.join(run, "final", f"owner{o:02d}")
        ms = sha256_file(os.path.join(d, "manifest.json"))
        if ms != fs["manifest_sha"]:
            raise Refusal(f"{d}/manifest.json: sha256 {ms}, CORE_CERTIFIED.json says {fs['manifest_sha']}")
        slices.append((o, d, json.load(open(os.path.join(d, "manifest.json")))))
    return cc_path, slices


def read_role(d, mf, role):
    r = mf["projection"]["roles"][role]
    p = os.path.join(d, role)
    with open(p, "rb") as f:
        buf = f.read()
    if len(buf) != r["bytes"] or hashlib.sha256(buf).hexdigest() != r["sha256"]:
        raise Refusal(f"{p}: {len(buf)} B / sha256 not the manifest's ({r['bytes']} B, {r['sha256']})")
    return buf, r["count"]


def slice_items(d, mf):
    """(digest, spec, value str) of a slice's nz.run, the values from its registry (codes I / V only)."""
    import sharded as sh
    import owner_resident as OR
    nz, nzc = read_role(d, mf, "nz.run")
    tab, tabc = read_role(d, mf, "registry.tab")
    heap, _ = read_role(d, mf, "registry.heap")
    _, unc = read_role(d, mf, "unknown.run")
    if unc:
        raise Refusal(f"{d}/unknown.run: {unc} entries, not 0")
    rows = np.frombuffer(tab, dtype=OR.REG_DT)
    if len(rows) != tabc:
        raise Refusal(f"{d}/registry.tab: {len(rows)} rows, {tabc} declared")
    digs = rows["d"]
    ents = list(sh.iter_run(nz, "drivers", nzc, f"{d}/nz.run"))
    q = np.array([e[0] for e in ents], dtype="S16")
    idx = np.searchsorted(digs, q)
    out, bad = [], Counter()
    for (dg, spec), i in zip(ents, idx.tolist()):
        if i >= len(rows) or tab[28 * i:28 * i + 16] != dg:
            bad["refused_value"] += 1
            continue
        code = int(rows["code"][i])
        if code not in (OR.I, OR.V):
            bad["refused_value"] += 1
            continue
        off, ln = int(rows["off"][i]), int(rows["len"][i])
        out.append((dg, spec, heap[off:off + ln].decode()))
    return out, bad


def dtless_items(path):
    j = json.load(open(path))
    det = j["system"]["determined_dtless"]
    if j["system"].get("inconsistent") or set(det) != set(j["unknowns"]):
        raise Refusal(f"{path}: inconsistent, or a DT-less unknown left undetermined")
    return [(bytes.fromhex(dg), bytes.fromhex(j["unknowns"][dg]["spec"]), det[dg]) for dg in sorted(det)]


CHUNK = 20_000


def map_units(src, L):
    """-> list of (unit name, loader) ; loader() -> (kind, items, extra counts, unit info)."""
    units = []
    if "run" in src:
        cc_path, slices = run_slices(src["run"])
        for o, d, mf in slices:
            def ld(d=d, mf=mf):
                items, bad = slice_items(d, mf)
                return "spec", [(s, v) for _, s, v in items], bad, {"slice": d, "nz": len(items) + sum(bad.values())}
            units.append((f"slice{o:02d}", ld))
    if "dtless" in src:
        def ld(p=src["dtless"]):
            items = dtless_items(p)
            return "spec", [(s, v) for _, s, v in items], Counter(), {"dtless": p, "digests": [d.hex() for d, _, _ in items]}
        units.append(("dtless", ld))
    if "pub" in src:
        import pyarrow.parquet as pq
        path = f"{ROOT}/data/f_graphs/f_graph_{int(src['pub'])}.parquet"
        nrg = pq.ParquetFile(path).metadata.num_row_groups
        for g in range(nrg):
            def ld(g=g, path=path):
                t = pq.ParquetFile(path).read_row_group(g).to_pydict()
                items = []
                for dial, cs, ns in zip(t["Dial"], t["Coefficients"], t["Numerators"]):
                    nums = ns.split(";")
                    if len(nums) != len(cs):
                        raise Refusal(f"{path} row group {g}: {len(nums)} numerators vs {len(cs)} characters")
                    for num, ch in zip(nums, cs):
                        if COEFF_DECODE_ALL[ch] != 0:
                            items.append((dial, num, ch))
                return "pub", items, Counter(), {"row_group": g}
            units.append((f"rg{g:03d}", ld))
    return units


def unit_done(ufile, ujson):
    """A unit is reused only if its file is the one its json recorded: the size, then the sha256."""
    if not os.path.exists(ujson) or not os.path.exists(ufile):
        return False
    j = json.load(open(ujson))
    return os.path.getsize(ufile) == j["bytes"] and sha256_file(ufile) == j["sha256"]


def source_identity(src, L):
    """What the work directory's units are a function of: the loop, and each source by its content's hash."""
    ident = {"L": L}
    if "run" in src:
        ident["run"] = {"path": os.path.realpath(src["run"]),
                        "core_certified_sha256": sha256_file(os.path.join(src["run"], "CORE_CERTIFIED.json"))}
    if "dtless" in src:
        ident["dtless"] = {"path": os.path.realpath(src["dtless"]), "sha256": sha256_file(src["dtless"])}
    if "pub" in src:
        ident["pub"] = {"loop": int(src["pub"]),
                        "sha256": sha256_file(f"{ROOT}/data/f_graphs/f_graph_{int(src['pub'])}.parquet")}
    return ident


def bind_work(work, ident):
    """The units are named by position (slice00, rg000, b000), so a work directory serves one set of inputs: it is
    bound to them at its first use, and a later export with other inputs is refused rather than fed stale units."""
    p = os.path.join(work, "inputs.json")
    if os.path.exists(p):
        if json.load(open(p)) != json.loads(json.dumps(ident)):
            raise Refusal(f"{work} was made for other inputs ({p}); use a new work directory")
    else:
        stale = [d for d in ("map", "reduce") if os.path.isdir(os.path.join(work, d)) and os.listdir(os.path.join(work, d))]
        if stale:
            raise Refusal(f"{work} holds units ({', '.join(stale)}/) bound to no inputs; use a new work directory")
        publish_json(p, ident)


def stage_map(src, L, work, procs):
    """One file per unit, its 256 buckets concatenated; the json (written last) holds the bucket offsets."""
    mdir = os.path.join(work, "map")
    os.makedirs(mdir, exist_ok=True)
    units = map_units(src, L)
    todo = [(u, ld) for u, ld in units if not unit_done(os.path.join(mdir, f"{u}.bin"), os.path.join(mdir, f"{u}.json"))]
    log(f"map: {len(units)} units, {len(units) - len(todo)} done, {len(todo)} to do")
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        for u, ld in todo:
            tu = time.time()
            kind, items, bad, info = ld()
            parts = [[] for _ in range(NB)]
            cnt = Counter(bad)
            ucpu = 0.0
            chunks = [(kind, items[i:i + CHUNK]) for i in range(0, len(items), CHUNK)]
            for blobs, c, dt in pool.imap(map_chunk, chunks):
                for b, blob in enumerate(blobs):
                    if blob:
                        parts[b].append(blob)
                cnt.update(c)
                ucpu += dt
            ufile = os.path.join(mdir, f"{u}.bin")
            tmp = f"{ufile}.tmp-{os.getpid()}"
            h = hashlib.sha256()
            offs = [0]
            with open(tmp, "wb") as f:
                for b in range(NB):
                    for blob in parts[b]:
                        f.write(blob)
                        h.update(blob)
                    offs.append(f.tell())
                f.flush()
                os.fsync(f.fileno())
            os.rename(tmp, ufile)
            rec = {"unit": u, "info": info, "items": len(items), "counts": dict(cnt), "cpu_s": round(ucpu, 1),
                   "wall_s": round(time.time() - tu, 1), "bytes": offs[-1], "sha256": h.hexdigest(), "offsets": offs}
            publish_json(os.path.join(mdir, f"{u}.json"), rec)
            log(f"map {u}: {len(items)} items, {dict(cnt)}, cpu {ucpu:.0f}s wall {time.time() - tu:.0f}s")
    summ = Counter()
    for u, _ in units:
        summ.update(json.load(open(os.path.join(mdir, f"{u}.json")))["counts"])
    return [u for u, _ in units], summ


# ------------------------------------------------------------------ reduce

def reduce_bucket(args):
    work, units, b = args
    from bootstrap_rules.graph import FGraph
    from bootstrap_rules.sideways_embed import solid_rotation
    from bootstrap_rules.embedding_cusp import image_is_3_connected
    import pyarrow as pa
    c0 = time.process_time()
    groups = defaultdict(list)
    for u in units:
        offs = json.load(open(os.path.join(work, "map", f"{u}.json")))["offsets"]
        with open(os.path.join(work, "map", f"{u}.bin"), "rb") as f:
            f.seek(offs[b])
            buf = f.read(offs[b + 1] - offs[b])
        off, end = 0, len(buf)
        while off < end:
            kl = buf[off]
            key = buf[off + 1:off + 1 + kl]
            ch = chr(buf[off + 1 + kl])
            nl = buf[off + 2 + kl]
            num = buf[off + 3 + kl:off + 3 + kl + nl].decode()
            off += 3 + kl + nl
            groups[key].append((num, ch))
    cnt = Counter()
    rows = []
    for key, lst in groups.items():
        n, adj = spec_codec.unpack(key)
        S = FGraph(n, adj)
        rot = solid_rotation(S)
        if rot is None:
            cnt["refused_nonplanar"] += len(lst)
            continue
        if not image_is_3_connected(S):
            cnt["refused_not3conn"] += len(lst)
            continue
        d1, d2 = dial_strings([[w - 1 for w in nb] for nb in rot])
        lst.sort()
        nums, chs = [], []
        for num, ch in lst:
            if nums and nums[-1] == num:
                cnt["refused_repeat"] += 1
                continue
            nums.append(num)
            chs.append(ch)
        rows.append((min(d1, d2), "".join(chs), ";".join(nums)))
        cnt["rows"] += 1
        cnt["fgraphs"] += len(nums)
    rows.sort()
    out = os.path.join(work, "reduce", f"b{b:03d}.arrow")
    tmp = f"{out}.tmp-{os.getpid()}"
    schema = pa.schema([("Dial", pa.string()), ("Coefficients", pa.string()), ("Numerators", pa.string())])
    with pa.OSFile(tmp, "wb") as sink:
        with pa.ipc.new_file(sink, schema) as w:
            for i in range(0, len(rows), 50_000):
                part = rows[i:i + 50_000]
                w.write_batch(pa.record_batch([[r[0] for r in part], [r[1] for r in part], [r[2] for r in part]],
                                              schema=schema))
    os.rename(tmp, out)
    rec = {"bucket": b, "counts": dict(cnt), "bytes": os.path.getsize(out), "sha256": sha256_file(out),
           "cpu_s": round(time.process_time() - c0, 1)}
    publish_json(os.path.join(work, "reduce", f"b{b:03d}.json"), rec)
    return rec


def stage_reduce(work, units, procs):
    rdir = os.path.join(work, "reduce")
    os.makedirs(rdir, exist_ok=True)

    def done(b):
        j = os.path.join(rdir, f"b{b:03d}.json")
        p = os.path.join(rdir, f"b{b:03d}.arrow")
        return os.path.exists(j) and os.path.exists(p) and unit_done(p, j)
    todo = [b for b in range(NB) if not done(b)]
    log(f"reduce: {NB - len(todo)} buckets done, {len(todo)} to do")
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        for rec in pool.imap_unordered(reduce_bucket, [(work, units, b) for b in todo]):
            pass
    summ = Counter()
    cpu = 0.0
    for b in range(NB):
        j = json.load(open(os.path.join(rdir, f"b{b:03d}.json")))
        summ.update(j["counts"])
        cpu += j["cpu_s"]
    return summ, cpu


# ------------------------------------------------------------------ write

def iter_bucket(path):
    import pyarrow as pa
    with pa.memory_map(path, "r") as src:
        r = pa.ipc.open_file(src)
        for i in range(r.num_record_batches):
            bt = r.get_batch(i)
            yield from zip(bt.column(0).to_pylist(), bt.column(1).to_pylist(), bt.column(2).to_pylist())


def stage_write(work, out, meta):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if pa.__version__ != "25.0.0":
        raise Refusal(f"pyarrow {pa.__version__}, the pre-registration freezes 25.0.0")
    schema = pa.schema([("Dial", pa.string()), ("Coefficients", pa.string()), ("Numerators", pa.string())],
                       metadata={"gr12": json.dumps(meta, sort_keys=True)})
    tmp = f"{out}.tmp-{os.getpid()}"
    w = pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=1, use_dictionary=True, version="2.6")
    its = [iter_bucket(os.path.join(work, "reduce", f"b{b:03d}.arrow")) for b in range(NB)]
    buf, n_rows, prev = [], 0, None
    for row in heapq.merge(*its):
        if prev is not None and row[0] <= prev:
            raise Refusal(f"rows not strictly increasing by dial at row {n_rows}")
        prev = row[0]
        buf.append(row)
        if len(buf) == ROW_GROUP:
            w.write_table(pa.table([[r[0] for r in buf], [r[1] for r in buf], [r[2] for r in buf]], schema=schema),
                          row_group_size=ROW_GROUP)
            n_rows += len(buf)
            buf = []
    if buf:
        w.write_table(pa.table([[r[0] for r in buf], [r[1] for r in buf], [r[2] for r in buf]], schema=schema),
                      row_group_size=ROW_GROUP)
        n_rows += len(buf)
    w.close()
    os.rename(tmp, out)
    return n_rows


def cmd_export(o):
    L = int(o["L"])
    src = parse_sources(o["source"])
    work, out = o["work"], o["out"]
    procs = int(o.get("procs", os.cpu_count()))
    os.makedirs(work, exist_ok=True)
    if os.path.exists(out):
        raise Refusal(f"{out} exists; refuse")
    import pynauty
    import pyarrow as pa
    if os.environ.get("BOOTSTRAP_RULES_ENGINE") != "nauty":
        raise Refusal("BOOTSTRAP_RULES_ENGINE must be nauty")
    if pa.__version__ != "25.0.0":                      # (checked again by the writer; here before the map and reduce)
        raise Refusal(f"pyarrow {pa.__version__}, the pre-registration freezes 25.0.0")
    bind_work(work, source_identity(src, L))
    tm = time.time()
    units, mcounts = stage_map(src, L, work, procs)
    t_map = time.time() - tm
    mcpu = sum(json.load(open(os.path.join(work, "map", f"{u}.json")))["cpu_s"] for u in units)
    tr = time.time()
    rcounts, rcpu = stage_reduce(work, units, procs)
    t_red = time.time() - tr
    source = {}
    if "run" in src:
        source["run"] = os.path.realpath(src["run"])
        source["core_certified_sha256"] = sha256_file(os.path.join(src["run"], "CORE_CERTIFIED.json"))
    if "dtless" in src:
        source["dtless"] = os.path.realpath(src["dtless"])
        source["dtless_sha256"] = sha256_file(src["dtless"])
        source["dtless_digests"] = [d.hex() for d, _, _ in dtless_items(src["dtless"])]
    if "pub" in src:
        p = f"{ROOT}/data/f_graphs/f_graph_{int(src['pub'])}.parquet"
        source["published"] = f"data/f_graphs/f_graph_{int(src['pub'])}.parquet"
        source["published_sha256"] = sha256_file(p)
    refusals = {k: v for k, v in sorted({**mcounts, **rcounts}.items()) if k.startswith("refused_")}
    meta = {"programme": PROGRAMME, "loop": L, "vertices": L + 4, "source": source,
            "rows": rcounts.get("rows", 0), "fgraphs": rcounts.get("fgraphs", 0), "refusals": refusals,
            "nonzero_only": True, "zero_statement": NONZERO_SENTENCE,
            "alphabet_extension": {ch: str(v) for ch, v in sorted(COEFF_DECODE_EXT.items())},
            "alphabet": "COEFF_DECODE (the published 70) + alphabet_extension",
            "conventions": "GR12_PREREG.md section 2: vertex letters = nauty canonical labelling of the solid "
                           "denominator alone; each dial list from its smallest letter, the smaller mirror; the "
                           "numerator the smallest image under the full Aut; rows by dial, numerators by string",
            "value_convention": o.get("value-convention", ""),
            "engine": "nauty", "pynauty": pynauty.__version__, "pyarrow": pa.__version__,
            "writer_commit": git_commit(), "label": o.get("label", "")}
    tw = time.time()
    n_rows = stage_write(work, out, meta)
    t_wr = time.time() - tw
    rep = {"programme": PROGRAMME, "stage": "export", "L": L, "out": out, "rows": n_rows, "meta": meta,
           "map_counts": dict(mcounts), "reduce_counts": dict(rcounts), "bytes": os.path.getsize(out),
           "sha256": sha256_file(out), "map_cpu_s": round(mcpu, 1), "reduce_cpu_s": round(rcpu, 1),
           "wall_s": {"map": round(t_map, 1), "reduce": round(t_red, 1), "write": round(t_wr, 1)}, "procs": procs}
    if n_rows != meta["rows"]:
        raise Refusal(f"wrote {n_rows} rows, the buckets hold {meta['rows']}")
    publish_json(o.get("report", out + ".export.json"), rep)
    log(f"export: {n_rows} rows, {meta['fgraphs']} f-graphs, refusals {refusals}, {rep['bytes']} B, sha256 {rep['sha256']}")
    return 0 if not refusals else 3


# ------------------------------------------------------------------ verify

def faces_ok(rot):
    """rot: 1-based per vertex. -> (ok, why): symmetric, simple lists, connected, every dart in one face, Euler."""
    n = len(rot)
    E = set()
    for v, nb in enumerate(rot, start=1):
        if len(set(nb)) != len(nb) or v in nb:
            return False, "a repeated neighbour or a loop"
        for w in nb:
            if not 1 <= w <= n or v not in rot[w - 1]:
                return False, "an asymmetric dial"
            E.add((min(v, w), max(v, w)))
    nxt = {}
    for v, nb in enumerate(rot, start=1):
        k = len(nb)
        for i, w in enumerate(nb):
            nxt[(w, v)] = (v, nb[(i + 1) % k])
    seen, F = set(), 0
    for e in nxt:
        if e in seen:
            continue
        F += 1
        cur = e
        while cur not in seen:
            seen.add(cur)
            cur = nxt[cur]
        if cur != e:
            return False, "a dart in two faces"
    if len(seen) != 2 * len(E):
        return False, "darts not all in faces"
    comp, stack = {1}, [1]
    while stack:
        v = stack.pop()
        for w in rot[v - 1]:
            if w not in comp:
                comp.add(w)
                stack.append(w)
    if len(comp) != n:
        return False, "disconnected"
    if n - len(E) + F != 2:
        return False, f"V - E + F = {n - len(E) + F}"
    return True, ""


def cyc_eq(a, b):
    a, b = list(a), list(b)
    if len(a) != len(b):
        return False
    if not a:
        return True
    try:
        k = b.index(a[0])
    except ValueError:
        return False
    return b[k:] + b[:k] == a


def verify_unit(args):
    path, g, lo, hi, want_B = args
    import pyarrow.parquet as pq
    from bootstrap_rules.graph import FGraph, fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.sideways_embed import solid_rotation
    c0 = time.process_time()
    t = pq.ParquetFile(path).read_row_group(g).slice(lo, hi - lo).to_pydict()
    recs = []
    bad = Counter()
    ex = []
    hist = Counter()
    rowsB = Counter()
    prev = None
    nq = next_ext = 0

    def fail(k, s):
        bad[k] += 1
        if len(ex) < 5:
            ex.append(f"{k}: {s}")
    for dial, cs, ns in zip(t["Dial"], t["Coefficients"], t["Numerators"]):
        if prev is not None and dial <= prev:
            fail("row_order", dial[:40])
        prev = dial
        if "q" in dial:
            nq += 1
        try:
            rot = parse_rotation(dial)
        except KeyError:
            fail("dial_letter", dial[:40])
            continue
        ok, why = faces_ok(rot)
        if not ok:
            fail("embedding", f"{why} {dial[:40]}")
        else:
            S = FGraph(len(rot), {e: 1 for e in parse_dial(dial)})
            r = solid_rotation(S)
            if r is None:
                fail("solid_rotation", dial[:40])
            elif not (all(cyc_eq(a, b) for a, b in zip(rot, r)) or all(cyc_eq(a, b[::-1]) for a, b in zip(rot, r))):
                fail("not_whitney", dial[:40])
            z = [[w - 1 for w in nb] for nb in rot]
            d1, d2 = dial_strings(z)
            if dial != d1 or d1 > d2:
                fail("convention", dial[:40])
            if want_B:
                rowsB[cert_digest(graph_key(S)[0])] += len(cs)
        nums = ns.split(";")
        if len(nums) != len(cs) or not cs:
            fail("lengths", dial[:40])
            continue
        if any(nums[i] >= nums[i + 1] for i in range(len(nums) - 1)):
            fail("numerator_order", dial[:40])
        for num, ch in zip(nums, cs):
            v = COEFF_DECODE_ALL.get(ch)
            if v is None:
                fail("char", repr(ch))
                continue
            if v == 0:
                fail("zero", dial[:40])
            if ch in COEFF_DECODE_EXT:
                next_ext += 1
            hist[ch] += 1
            try:
                fg = fgraph_from_row(dial, num)
            except (ValueError, KeyError) as e:
                fail("unreadable", f"{e}"[:60])
                continue
            recs.append((cert_digest(graph_key(fg)[0]), ch.encode()))
    arr = np.array(recs, dtype=REC)
    arr.sort(order="d")
    return {"g": g, "lo": lo, "hi": hi, "first": t["Dial"][0] if t["Dial"] else None, "last": prev,
            "recs": arr.tobytes(), "bad": bad, "ex": ex, "hist": hist, "rowsB": rowsB, "nq": nq, "next": next_ext,
            "cpu": time.process_time() - c0}


def truth_emit_part(args):
    path, a, b = args
    c0 = time.process_time()
    recs, cnt, cache = [], Counter(), {}
    with open(path, "rb") as f:
        f.seek(a)
        data = f.read(b - a)
    prev = None
    for line in data.split(b"\n"):
        if not line:
            continue
        d, st, v = line.split(b"\t")
        if prev is not None and d <= prev:
            cnt["unsorted"] += 1
        prev = d
        cnt[st.decode()] += 1
        if st != b"nonzero":
            continue
        ch = cache.get(v)
        if ch is None:
            ch = CHAR_OF.get(Fraction(v.decode()))
            if ch is None or Fraction(v.decode()) == 0:
                cnt["truth_outside_alphabet_or_zero"] += 1
                continue
            cache[v] = ch = ch.encode()
        recs.append((bytes.fromhex(d.decode()), ch))
    arr = np.array(recs, dtype=REC)
    return arr.tobytes(), cnt, time.process_time() - c0


def truth_pub_unit(args):
    L, g, lo, hi, want_B = args
    import pyarrow.parquet as pq
    from bootstrap_rules.graph import FGraph, fgraph_from_row
    from bootstrap_rules.symmetry import graph_key
    from bootstrap_rules.canonical import cert_digest
    c0 = time.process_time()
    t = pq.ParquetFile(f"{ROOT}/data/f_graphs/f_graph_{L}.parquet").read_row_group(g).slice(lo, hi - lo).to_pydict()
    recs, rowsB, cnt = [], Counter(), Counter()
    for dial, cs, ns in zip(t["Dial"], t["Coefficients"], t["Numerators"]):
        k = 0
        for num, ch in zip(ns.split(";"), cs):
            if COEFF_DECODE_ALL[ch] == 0:
                continue
            k += 1
            recs.append((cert_digest(graph_key(fgraph_from_row(dial, num))[0]), ch.encode()))
        if k:
            cnt["rows"] += 1
            if want_B:
                rowsB[cert_digest(graph_key(FGraph(len(dial.split(",")), {e: 1 for e in parse_dial(dial)}))[0])] += k
    return np.array(recs, dtype=REC).tobytes(), cnt, rowsB, time.process_time() - c0


def split_units(path, per=125_000):
    import pyarrow.parquet as pq
    md = pq.ParquetFile(path).metadata
    out = []
    for g in range(md.num_row_groups):
        n = md.row_group(g).num_rows
        for lo in range(0, n, per):
            out.append((g, lo, min(n, lo + per)))
    return out


class PrefixSink:
    def __init__(self, d):
        os.makedirs(d, exist_ok=True)
        self.d = d
        self.fh = [open(os.path.join(d, f"p{p:03d}.bin"), "wb") for p in range(NB)]
        self.n = 0

    def add(self, blob):
        arr = np.frombuffer(blob, dtype=REC)
        if not len(arr):
            return
        arr = np.sort(arr, order="d")
        first = np.frombuffer(arr["d"].tobytes(), dtype=np.uint8)[::16]
        cuts = np.searchsorted(first, np.arange(NB + 1))
        for p in range(NB):
            a, b = cuts[p], cuts[p + 1]
            if b > a:
                self.fh[p].write(arr[a:b].tobytes())
        self.n += len(arr)

    def close(self):
        for f in self.fh:
            f.close()


def compare_prefix(args):
    wdir, p, fam = args
    ours = np.fromfile(os.path.join(wdir, "ours", f"p{p:03d}.bin"), dtype=REC)
    tru = np.fromfile(os.path.join(wdir, "truth", f"p{p:03d}.bin"), dtype=REC)
    ours = np.sort(ours, order="d")
    tru = np.sort(tru, order="d")
    res = Counter()
    res["ours"] = len(ours)
    res["truth"] = len(tru)
    res["ours_repeat"] = int(np.count_nonzero(ours["d"][1:] == ours["d"][:-1])) if len(ours) > 1 else 0
    res["truth_repeat"] = int(np.count_nonzero(tru["d"][1:] == tru["d"][:-1])) if len(tru) > 1 else 0
    ex = []
    if not (len(ours) == len(tru) and np.array_equal(ours["d"], tru["d"]) and np.array_equal(ours["c"], tru["c"])):
        ob, tb, k = ours.tobytes(), tru.tobytes(), REC.itemsize   # raw: bytes(<S16 item>) drops trailing NULs
        od = {ob[k * i:k * i + 16]: ob[k * i + 16:k * (i + 1)] for i in range(len(ours))}
        td = {tb[k * i:k * i + 16]: tb[k * i + 16:k * (i + 1)] for i in range(len(tru))}
        miss = set(td) - set(od)
        extra = set(od) - set(td)
        diff = [d for d in set(od) & set(td) if od[d] != td[d]]
        res["missing"] = len(miss)
        res["extra"] = len(extra)
        res["value_differs"] = len(diff)
        res["multiset_differs"] = 1
        ex = [f"missing {d.hex()}" for d in sorted(miss)[:2]] + [f"extra {d.hex()}" for d in sorted(extra)[:2]] + \
             [f"value {d.hex()} ours {od[d]} truth {td[d]}" for d in sorted(diff)[:2]]
    fres, nres = Counter(), Counter()
    if fam:
        # a numpy "S16" item read back as bytes loses its trailing NUL bytes (GR12_PREREG.md Amendment 3): the
        # comparisons are made on the records' raw bytes, never on bytes(ours["d"][i])
        raw, k = ours.tobytes(), REC.itemsize
        idx = np.searchsorted(ours["d"], np.array([d for d, _ in fam], dtype="S16"))
        for (d, ch), i in zip(fam, idx.tolist()):
            present = i < len(ours) and raw[k * i:k * i + 16] == d
            if ch is None:
                c = "zero_absent" if not present else "zero_present"
            elif not present:
                c = "missing"
            elif raw[k * i + 16:k * (i + 1)] == ch:
                c = "equal"
            else:
                c = "differs"
            fres[c] += 1
            if d[-1] == 0:      # Amendment 3: the members the bug touched, counted apart
                nres[c] += 1
    return p, res, ex, fres, nres


def load_family(path, s):
    z = np.load(path, allow_pickle=False)
    n = len(z["digest"])
    if z["digest"].shape != (n, 16) or z["digest"].dtype != np.uint8:
        raise Refusal(f"{path}: digest is {z['digest'].dtype} {z['digest'].shape}, not uint8 ({n}, 16)")
    for k in ("fam", "x0n", "x0d", "nn", "nd"):
        if z[k].shape != (n,):
            raise Refusal(f"{path}: {k} has shape {z[k].shape}, not ({n},)")
    out = []
    zero = 0
    for d, f, a, b, c, e in zip(z["digest"], z["fam"].tolist(), z["x0n"].tolist(), z["x0d"].tolist(),
                                z["nn"].tolist(), z["nd"].tolist()):
        v = Fraction(a, b) + s[int(f)] * Fraction(c, e)
        if v == 0:
            zero += 1
            ch = None
        else:
            ch = CHAR_OF.get(v)
            if ch is None:
                raise Refusal(f"family member {bytes(d).hex()}: value {v} outside the alphabet")
            ch = ch.encode()
        out.append((bytes(d), ch))
    return out, zero


def cmd_verify(o):
    import pyarrow.parquet as pq
    path, L, wdir = o["file"], int(o["L"]), o["work"]
    procs = int(o.get("procs", os.cpu_count()))
    truth = parse_sources(o["truth"])
    want_B = "published-B" in o
    if os.environ.get("BOOTSTRAP_RULES_ENGINE") != "nauty":
        raise Refusal("BOOTSTRAP_RULES_ENGINE must be nauty")
    if os.path.exists(wdir):
        raise Refusal(f"{wdir} exists; refuse")
    os.makedirs(wdir)
    rep = {"programme": PROGRAMME, "stage": "verify", "L": L, "file": path, "file_bytes": os.path.getsize(path),
           "file_sha256": sha256_file(path), "truth": o["truth"], "verifier_commit": git_commit(), "checks": {}}
    fails = []
    # the footer
    md = pq.ParquetFile(path).metadata
    meta = json.loads(md.metadata[b"gr12"].decode())
    ext = {ch: str(v) for ch, v in sorted(COEFF_DECODE_EXT.items())}
    rep["footer"] = meta
    rep["checks"]["footer_alphabet"] = meta.get("alphabet_extension") == ext and meta.get("nonzero_only") is True
    if not rep["checks"]["footer_alphabet"]:
        fails.append("footer_alphabet")
    rep["row_groups"] = md.num_row_groups
    rep["rows"] = md.num_rows
    ctx = get_context("fork")
    # ours
    tv = time.time()
    units = split_units(path)
    ours = PrefixSink(os.path.join(wdir, "ours"))
    bad, ex, hist, rowsB = Counter(), [], Counter(), Counter()
    edges = []
    cpu = 0.0
    nq = n_ext = 0
    with ctx.Pool(procs) as pool:
        for r in pool.imap(verify_unit, [(path, g, lo, hi, want_B) for g, lo, hi in units]):
            ours.add(r["recs"])
            bad.update(r["bad"])
            ex += r["ex"][:max(0, 10 - len(ex))]
            hist.update(r["hist"])
            rowsB.update(r["rowsB"])
            edges.append((r["first"], r["last"]))
            cpu += r["cpu"]
            nq += r["nq"]
            n_ext += r["next"]
    ours.close()
    for (f1, l1), (f2, l2) in zip(edges, edges[1:]):
        if l1 is not None and f2 is not None and f2 <= l1:
            bad["row_order"] += 1
    rep["verify_cpu_s"] = round(cpu, 1)
    rep["verify_wall_s"] = round(time.time() - tv, 1)
    rep["fgraphs"] = ours.n
    rep["rows_with_q"] = nq
    rep["fgraphs_extended_char"] = n_ext
    rep["Aprime_and_read"] = {"failures": dict(bad), "examples": ex}
    rep["checks"]["Aprime"] = not bad
    if bad:
        fails.append("Aprime")
    rep["histogram"] = {str(COEFF_DECODE_ALL[ch]): n for ch, n in sorted(hist.items(), key=lambda x: -x[1])}
    # the truth
    tt = time.time()
    tr = PrefixSink(os.path.join(wdir, "truth"))
    tcnt, trowsB, tcpu = Counter(), Counter(), 0.0
    with ctx.Pool(procs) as pool:
        if "run" in truth:
            emit = os.path.join(truth["run"], "emit.tsv")
            size = os.path.getsize(emit)
            cuts = [0]
            with open(emit, "rb") as f:
                step = max(1, size // (4 * procs))
                pos = step
                while pos < size:
                    f.seek(pos)
                    f.readline()
                    q = f.tell()
                    if q >= size:
                        break
                    if q > cuts[-1]:
                        cuts.append(q)
                    pos = q + step
            cuts.append(size)
            for blob, c, dt in pool.imap(truth_emit_part, [(emit, a, b) for a, b in zip(cuts, cuts[1:])]):
                tr.add(blob)
                tcnt.update(c)
                tcpu += dt
            rep["emit_sha256"] = sha256_file(emit)
        if "pub" in truth:
            pub = f"{ROOT}/data/f_graphs/f_graph_{int(truth['pub'])}.parquet"
            for blob, c, rb, dt in pool.imap(truth_pub_unit, [(int(truth["pub"]), g, lo, hi, want_B)
                                                               for g, lo, hi in split_units(pub)]):
                tr.add(blob)
                tcnt.update(c)
                trowsB.update(rb)
                tcpu += dt
            rep["published_sha256"] = sha256_file(pub)
    if "dtless" in truth:
        items = dtless_items(truth["dtless"])
        recs = []
        for d, _spec, vs in items:
            ch, v = char_of_value(vs)
            if ch is None or v == 0:
                tcnt["truth_outside_alphabet_or_zero"] += 1
                continue
            recs.append((d, ch.encode()))
        tr.add(np.array(recs, dtype=REC).tobytes())
        tcnt["dtless"] += len(recs)
        rep["dtless_sha256"] = sha256_file(truth["dtless"])
    tr.close()
    rep["truth_counts"] = dict(tcnt)
    rep["truth_fgraphs"] = tr.n
    rep["truth_cpu_s"] = round(tcpu, 1)
    rep["truth_wall_s"] = round(time.time() - tt, 1)
    for k in ("unsorted", "truth_outside_alphabet_or_zero"):
        if tcnt.get(k):
            fails.append(f"truth_{k}")
    # famcheck input
    fam_by = defaultdict(list)
    if "family" in o:
        s = [Fraction(x) for x in o["s"].split(",")]
        fam, fzero = load_family(o["family"], s)
        for d, ch in fam:
            fam_by[d[0]].append((d, ch))
        rep["family"] = {"path": o["family"], "sha256": sha256_file(o["family"]), "members": len(fam),
                         "zero_valued": fzero, "s_large": str(s[0]), "s_small": str(s[1])}
    # compare
    agg, aex, fagg, nagg = Counter(), [], Counter(), Counter()
    with ctx.Pool(procs) as pool:
        for p, res, e, fres, nres in pool.imap_unordered(compare_prefix,
                                                         [(wdir, p, fam_by.get(p, [])) for p in range(NB)]):
            agg.update(res)
            aex += e
            fagg.update(fres)
            nagg.update(nres)
    rep["A"] = {"counts": dict(agg), "examples": sorted(aex)[:10]}
    okA = (agg["ours"] == agg["truth"] and not agg["multiset_differs"] and not agg["ours_repeat"]
           and not agg["truth_repeat"])
    rep["checks"]["A"] = okA
    if not okA:
        fails.append("A")
    if want_B:
        okB = rowsB == trowsB
        rep["B"] = {"rows_ours": sum(1 for _ in rowsB), "rows_published": tcnt.get("rows", 0),
                    "denominators_published": len(trowsB), "fgraphs_ours": sum(rowsB.values()),
                    "fgraphs_published": sum(trowsB.values()), "equal": okB,
                    "differ": len(set(rowsB.items()) ^ set(trowsB.items()))}
        rep["checks"]["B"] = okB and rep["rows"] == tcnt.get("rows", 0)
        if not rep["checks"]["B"]:
            fails.append("B")
    if "family" in o:
        rep["famcheck"] = dict(fagg)
        rep["famcheck_nul"] = dict(nagg)       # reported here; judged by gr12_check.py l13v
        okF = (fagg["equal"] == rep["family"]["members"] - rep["family"]["zero_valued"]
               and fagg["zero_absent"] == rep["family"]["zero_valued"])
        rep["checks"]["famcheck"] = okF
        if not okF:
            fails.append("famcheck")
    if "expect-dtless" in o:
        exp = dict(x.split(":", 1) for x in o["expect-dtless"].split(","))
        dl = json.load(open(truth["dtless"]))["system"]["determined_dtless"]
        got = {}
        for pre, vs in exp.items():
            m = [d for d in dl if d.startswith(pre)]
            got[pre] = [(d, dl[d]) for d in m]
        okD = len(dl) == len(exp) and all(len(got[p]) == 1 and Fraction(got[p][0][1]) == Fraction(v)
                                          for p, v in exp.items())
        # and each is in the file at that value (A covers it; restated)
        rep["dtless"] = {"expected": exp, "found": got, "n": len(dl)}
        rep["checks"]["dtless"] = okD
        if not okD:
            fails.append("dtless")
    if "expect-hist" in o:
        want = Counter()
        for line in open(o["expect-hist"]):
            if line.strip():
                n, v = line.split()
                want[str(Fraction(v))] += int(n)
        for x in o.get("hist-plus", "").split(","):
            if x:
                want[str(Fraction(x))] += 1
        got = Counter({str(COEFF_DECODE_ALL[ch]): n for ch, n in hist.items()})
        okH = got == want
        rep["hist_check"] = {"values_expected": len(want), "values_found": len(got), "equal": okH,
                             "fgraphs_expected": sum(want.values()),
                             "differ": {k: [want.get(k, 0), got.get(k, 0)] for k in set(want) | set(got)
                                        if want.get(k, 0) != got.get(k, 0)}}
        rep["checks"]["histogram"] = okH
        if not okH:
            fails.append("histogram")
    rep["fails"] = fails
    rep["verdict"] = "PASS" if not fails else "FAIL"
    publish_json(o["out"], rep)
    log(f"verify {path}: {rep['verdict']} {fails} | f-graphs {ours.n} truth {tr.n} | A {dict(agg)}")
    return 0 if not fails else 1


# ------------------------------------------------------------------ mutate (check C)

def cmd_mutate(o):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path, kind, out = o["file"], o["kind"], o["out"]
    pf = pq.ParquetFile(path)
    meta = json.loads(pf.metadata.metadata[b"gr12"].decode())
    t = pf.read().to_pydict()
    D, C, N = t["Dial"], t["Coefficients"], t["Numerators"]
    note = ""
    if kind == "coef":
        i = 0
        new = "b" if C[i][0] != "b" else "a"
        note = f"row 0 numerator 0: {C[i][0]} -> {new}"
        C[i] = new + C[i][1:]
    elif kind == "ext":
        i = 0
        note = f"row 0 numerator 0: {C[i][0]} -> #"
        C[i] = "#" + C[i][1:]
    elif kind == "drop":
        i = next(k for k in range(len(D)) if len(C[k]) > 1)
        note = f"row {i}: numerator 0 dropped"
        C[i] = C[i][1:]
        N[i] = ";".join(N[i].split(";")[1:])
    elif kind == "move":
        i = next(k for k in range(len(D)) if len(C[k]) > 1)
        j = i + 1
        nums = N[i].split(";")
        note = f"row {i} numerator 0 moved to row {j}"
        N[j] = N[j] + ";" + nums[0]
        C[j] = C[j] + C[i][0]
        N[i] = ";".join(nums[1:])
        C[i] = C[i][1:]
    elif kind == "swap":
        i = next(k for k in range(len(D)) if len(D[k].split(",")[0]) >= 4)
        fs = D[i].split(",")
        f0 = fs[0]
        fs[0] = f0[1] + f0[0] + f0[2:]
        note = f"row {i} vertex a: {f0} -> {fs[0]}"
        D[i] = ",".join(fs)
    elif kind == "mirror":
        for i in range(len(D)):
            rot = [[LETTER_TO_NODE[ch] - 1 for ch in f] for f in D[i].split(",")]
            d1, d2 = dial_strings(rot)
            if d2 != d1:
                note = f"row {i}: the dial replaced by its mirror"
                D[i] = d2
                break
    elif kind == "meta":
        meta["alphabet_extension"]["#"] = "-7"
        note = "footer: # -> -7"
    else:
        raise Refusal(f"unknown mutant {kind}")
    schema = pa.schema([("Dial", pa.string()), ("Coefficients", pa.string()), ("Numerators", pa.string())],
                       metadata={"gr12": json.dumps(meta, sort_keys=True)})
    pq.write_table(pa.table([D, C, N], schema=schema), out, compression="zstd", compression_level=1,
                   row_group_size=ROW_GROUP)
    print(json.dumps({"mutant": kind, "note": note, "out": out}))
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    o = opts_of(argv[1:])
    try:
        return {"export": cmd_export, "verify": cmd_verify, "mutate": cmd_mutate}[argv[0]](o)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
