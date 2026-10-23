"""l13_memory M-3 (PREREG_M3.md E4): the flat tail against the code it replaces.

`_run_tail_ref` below is a VERBATIM copy of `owner_resident._run_tail` as of the
M-2 commit `a64f985` (the object form: a dict of records, a dict-of-dicts watch
index, a deque of keys). The new `owner_resident._run_tail` must give, on every
input here, either the same outputs byte for byte (values.tab, parked.keys,
owner<o>.keys, the segment streams, the four tail counters, the segments block)
or the same refusal. The single-fault cases compare the refusal's message too,
except an unregistered member, where the reference fails with a KeyError at its
first lookup and the flat form refuses before solving (both fail).

Inputs are hand-built ConvLayout barriers: random consistent systems over
digests with trailing / embedded NUL bytes and owner-boundary prefixes,
repeated members, large automorphism counts, registry codes I / Z / U / V and an
unknown code, g0 over the previous registry, layers (elim, C1..CG) over both and
a later layer over an earlier one, plus inconsistent systems, unsorted and
cross-owner record files, duplicate keys and malformed files.
"""
import os
import random
import shutil
import sys
import time
import types
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import owner_resident as OR                                               # noqa: E402
from owner_resident import (ShardRefusal, View, classify, enc_records, enc_values,   # noqa: E402
                            iter_records, load_view, owner_of, pub, publish_same_ok, verified)


# ------------------------------------------------------------------ the reference (verbatim)

def _run_tail_ref(lay, N, G, empty=False):
    """Today's solve() over every owner's residue after generation G, with
    the hydrated view; per-owner segments (T2_DESIGN A5). `empty`: the
    switch rule did not fire -- publish an empty tail (K reads it)."""
    t0 = time.time()
    owner = owner_of(N)
    recs = {}
    if not empty:
        view = load_view(lay, N, G + 1)
        for o in range(N):
            cd = lay.C(G, o)
            m = lay.load(cd)
            for k, p, r in iter_records(verified(cd, "next_blocked.bin", m)):
                if k in recs:
                    raise ShardRefusal("tail: duplicate key across owners")
                recs[k] = (p, r)
    else:
        view = View(N)
    val = {}
    blocked, watch = {}, defaultdict(dict)

    def value_of(d):
        v = val.get(d)
        if v is not None:
            return v
        return view.value_of(d)

    lv = types.SimpleNamespace(frac=view.frac, value_of=value_of)
    queue = deque(recs)
    pending = dict(recs)
    consumed = []
    while queue:
        key = queue.popleft()
        rec = pending.pop(key, None)
        if rec is None:
            rec = blocked.get(key)
            if rec is None:
                continue
        pairs, rhs = rec
        cls, payload = classify(lv, pairs, rhs)
        if cls == "O":
            if key not in blocked:
                blocked[key] = rec
            for d, _a in pairs:
                if value_of(d) is None:
                    watch[d][key] = None
            continue
        if cls == "V":
            d, v = payload
            old = value_of(d)
            if old is None:
                val[d] = v
                for k2 in watch.pop(d, {}):
                    queue.append(k2)
            elif old != v:
                raise ShardRefusal("tail: value disagreement")
        blocked.pop(key, None)
        consumed.append((key, pairs, rhs))
    consumed.sort(key=lambda r: r[0])
    tdir = lay.outdir("tail")
    os.makedirs(tdir, exist_ok=lay.executor)
    segdir = lay.segdir("tail")
    os.makedirs(segdir, exist_ok=True)
    files, segs = {}, {}
    by_owner = defaultdict(list)
    for r in consumed:
        by_owner[owner(r[0])].append(r)
    for o in range(N):
        s = publish_same_ok(segdir, f"owner{o}.stream", enc_records(by_owner[o]))
        segs[str(o)] = {"path": lay.segpath("tail", o), **s, "count": len(by_owner[o])}
        files[f"owner{o}.keys"] = pub(tdir, f"owner{o}.keys", b"".join(k for k, _p, _r in by_owner[o]), len(by_owner[o]))
    files["values.tab"] = pub(tdir, "values.tab", enc_values(sorted((d, str(v)) for d, v in val.items())), len(val))
    files["parked.keys"] = pub(tdir, "parked.keys", b"".join(sorted(blocked)), len(blocked))
    lay.finish(tdir, "tail", files,
               {"records_in": len(recs), "consumed": len(consumed), "parked": len(blocked),
                "values": len(val), **(view.stats() if not empty else {})},
               {"after_generation": G, "segments": segs}, time.time() - t0)
    return len(recs), len(val), len(blocked)


# ------------------------------------------------------------------ building a barrier

B = "round001_r0"
FR = [Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-3, 4), Fraction(2),
      Fraction(17, 8), Fraction(-57, 8), Fraction(5, 3)]


def _files(d, named):
    os.makedirs(d, exist_ok=True)
    files = {n: OR.pub(d, n, data, cnt) for n, (data, cnt) in named.items()}
    OR.publish_manifest(d, {"kind": "test", "files": files, "counters": {}})


def _digest_pool(rng, n, N):
    """Random digests plus the adversarial shapes: trailing NULs, embedded NULs,
    the all-zero digest, and owner-boundary prefixes."""
    out = set()
    while len(out) < n:
        out.add(bytes(rng.getrandbits(8) for _ in range(16)))
    out = sorted(out)
    extra = [bytes(16), bytes(15) + b"\x01", out[0][:9] + bytes(7), out[1][:3] + bytes(2) + out[1][5:11] + bytes(5)]
    for o in range(1, N):
        lo, _hi = OR.owner_bounds(o, N)
        extra += [lo, lo[:2] + bytes(13) + b"\x07", (int.from_bytes(lo[:2], "big") - 1).to_bytes(2, "big") + b"\xff" * 14]
    return sorted(set(out) | set(extra))


def build(tmp, spec, N, G):
    """spec: regs[o] / g0[o]: [(digest, code, value_str|None)]; layers: {"elim": {d: s}, 1: {...}, ...};
    files[o]: next_blocked.bin bytes. -> (run, prev)."""
    run = Path(tmp) / "run"
    prev = {}
    for o in range(N):
        d = run / "start" / "K" / f"owner{o}"
        rows = sorted((dg, code, 0, 0, s) for dg, code, s in spec["regs"][o])
        tab, heap = OR.enc_registry(rows)
        _files(d, {"registry.tab": (tab, len(rows)), "registry.heap": (heap, 1 if heap else 0)})
        prev[o] = str(d)
        rows = sorted((dg, code, 0, 0, s) for dg, code, s in spec["g0"][o])
        tab, heap = OR.enc_registry(rows)
        _files(run / B / "R" / f"owner{o}", {"g0.reg": (tab, len(rows)), "g0.heap": (heap, 1 if heap else 0)})
        for g in range(1, G + 1):
            vals = spec["layers"].get(g, {}).get(o, {})
            named = {"values.tab": (enc_values(sorted(vals.items())), len(vals))}
            if g == G:
                named["next_blocked.bin"] = (spec["files"][o], 0)
            _files(run / B / f"C{g}" / f"owner{o}", named)
    if spec["layers"].get("elim") is not None:
        vals = spec["layers"]["elim"]
        _files(run / B / "elim", {"values.tab": (enc_values(sorted(vals.items())), len(vals))})
    return run, prev


def random_spec(seed, N=3, G=2, n_dig=60, n_rec=120, inconsistent=False, sort_files=True):
    rng = random.Random(seed)
    pool = _digest_pool(rng, n_dig, N)
    owner = owner_of(N)
    value = {d: rng.choice(FR) for d in pool}
    regs = [[] for _ in range(N)]
    g0 = [[] for _ in range(N)]
    layers = {"elim": {} if rng.random() < 0.5 else None}
    for g in range(1, G + 1):
        layers[g] = {o: {} for o in range(N)}
    kind = {}
    for d in pool:
        o = owner(d)
        k = rng.choice(["I", "V", "Z", "U", "U", "U", "X", "layer", "g0U", "g0V", "both"])
        if k == "Z":
            value[d] = Fraction(0)
        kind[d] = k
        if k == "I":
            regs[o].append((d, OR.I, str(value[d])))
        elif k == "V":
            regs[o].append((d, OR.V, str(value[d])))
        elif k == "Z":
            regs[o].append((d, OR.Z, None))
        elif k == "U":
            regs[o].append((d, OR.U, None))
        elif k == "X":                                   # an unknown code: the view reads it as unvalued
            regs[o].append((d, 7, None))
        elif k == "g0U":
            g0[o].append((d, OR.U, None))
        elif k == "g0V":
            regs[o].append((d, OR.U, None))
            g0[o].append((d, OR.V, str(value[d])))       # g0 wins over the previous registry
        elif k == "both":
            regs[o].append((d, OR.V, str(value[d] + 1)))  # a stale value the delta overrides
            g0[o].append((d, OR.I, str(value[d])))
        else:                                            # registered unknown, valued by a layer
            regs[o].append((d, OR.U, None))
            choices = [g for g in range(1, G + 1)] + (["elim"] if layers["elim"] is not None else [])
            g = rng.choice(choices)
            s = str(value[d])
            if g == "elim":
                layers["elim"][d] = s
            else:
                layers[g][rng.randrange(N)][d] = s
            if g != G and rng.random() < 0.3:            # a later layer repeats it (later wins in the dict)
                layers[G][rng.randrange(N)][d] = s if rng.random() < 0.5 else f"{value[d].numerator * 2}/{value[d].denominator * 2}"
    unknownish = [d for d in pool if kind[d] in ("U", "X", "g0U")]
    # "free" unknowns appear only two at a time, so the records naming them are parked
    free = unknownish[:max(2, len(unknownish) // 5)] if len(unknownish) >= 4 else []
    unknownish = [d for d in unknownish if d not in free]
    pool_nf = [d for d in pool if d not in free]
    keys = set()
    while len(keys) < n_rec:
        keys.add(bytes(rng.getrandbits(8) for _ in range(16)))
    keys = sorted(keys)
    if keys[0][:12] + bytes(4) not in keys:
        keys.append(keys[0][:12] + bytes(4))              # a key with trailing NULs
    recs = []
    for k in keys:
        n = rng.choice([1, 1, 2, 2, 2, 3, 3, 4, 5, 7])
        mem = [rng.choice(unknownish) if (unknownish and rng.random() < 0.45) else rng.choice(pool_nf) for _ in range(n)]
        if free and rng.random() < 0.12:
            mem += rng.sample(free, 2)
        if rng.random() < 0.05:
            mem.append(mem[0])                           # a repeated member
        # l13_memory M-6a: a record's counts are u16, so the largest draw is 65,535
        auts = [rng.choice([1, 1, 2, 4, 8, 65535]) for _ in mem]
        rhs = sum((value[d] / a for d, a in zip(mem, auts)), Fraction(0))
        recs.append((k, list(zip(mem, auts)), str(rhs)))
    if inconsistent:
        for i in rng.sample(range(len(recs)), max(1, len(recs) // 25)):
            k, p, r = recs[i]
            recs[i] = (k, p, str(Fraction(r) + 1))
    files = [[] for _ in range(N)]
    for r in recs:
        o = owner(r[0]) if sort_files else rng.randrange(N)
        files[o].append(r)
    if sort_files:
        files = [sorted(f, key=lambda r: r[0]) for f in files]
    else:
        for f in files:
            rng.shuffle(f)
    spec = {"regs": regs, "g0": g0, "layers": layers,
            "files": [enc_records(f) for f in files]}
    return spec


# ------------------------------------------------------------------ running and comparing

def _outputs(run, N):
    tdir = run / B / "tail"
    sdir = run / "segments" / B / "tail"
    out = {}
    for n in ["values.tab", "parked.keys"] + [f"owner{o}.keys" for o in range(N)]:
        out[n] = (tdir / n).read_bytes()
    for o in range(N):
        out[f"seg{o}"] = (sdir / f"owner{o}.stream").read_bytes()
    m = OR.load_manifest(tdir)
    out["files"] = m["files"]
    out["counters4"] = {k: m["counters"][k] for k in ("records_in", "consumed", "parked", "values")}
    out["segments"] = m["segments"]
    out["after_generation"] = m["after_generation"]
    return out


def _run(fn, tmp, spec, N, G, empty=False):
    run, prev = build(tmp, spec, N, G)
    lay = OR.ConvLayout(str(run), B, N, prev)
    try:
        fn(lay, N, G, empty=empty)
    except ShardRefusal as e:
        return ("refused", str(e))
    except Exception as e:                               # noqa: BLE001 -- the reference's KeyError
        return ("failed", type(e).__name__)
    return ("ok", _outputs(run, N))


def both(tmp_path, spec, N, G, empty=False):
    a = _run(_run_tail_ref, tmp_path / "ref", spec, N, G, empty)
    b = _run(OR._run_tail, tmp_path / "new", spec, N, G, empty)
    return a, b


# ------------------------------------------------------------------ the tests

@pytest.mark.parametrize("seed", range(24))
def test_flat_tail_equals_the_reference_on_consistent_systems(tmp_path, seed):
    N, G = (1, 2, 3, 4)[seed % 4], 1 + seed % 3
    spec = random_spec(seed, N=N, G=G, n_dig=40 + 7 * seed, n_rec=60 + 13 * seed)
    a, b = both(tmp_path, spec, N, G)
    assert a[0] == "ok", a
    assert a == b


def test_the_generator_exercises_the_solve(tmp_path):
    """A positive control on the inputs themselves: across the seeds the tail
    values digests, consumes after wake-ups and parks records."""
    tot = defaultdict(int)
    for seed in range(12):
        N, G = 1 + seed % 4, 1 + seed % 3
        spec = random_spec(seed, N=N, G=G, n_dig=40 + 7 * seed, n_rec=60 + 13 * seed)
        a = _run(_run_tail_ref, tmp_path / f"s{seed}", spec, N, G)
        assert a[0] == "ok"
        for k, v in a[1]["counters4"].items():
            tot[k] += v
    assert tot["values"] > 50 and tot["parked"] > 20 and tot["consumed"] > 200


@pytest.mark.parametrize("seed", range(16))
def test_flat_tail_equals_the_reference_on_inconsistent_systems(tmp_path, seed):
    """Same refusal (message included) or the same outputs: the flat form
    examines the records in the reference's order."""
    N, G = 1 + seed % 3, 1 + seed % 2
    spec = random_spec(1000 + seed, N=N, G=G, n_dig=30 + 5 * seed, n_rec=80 + 11 * seed, inconsistent=True)
    a, b = both(tmp_path, spec, N, G)
    assert a == b


def test_inconsistent_systems_do_refuse_somewhere(tmp_path):
    """The inconsistent family is not vacuous: most seeds refuse."""
    n = 0
    for seed in range(16):
        N, G = 1 + seed % 3, 1 + seed % 2
        spec = random_spec(1000 + seed, N=N, G=G, n_dig=30 + 5 * seed, n_rec=80 + 11 * seed, inconsistent=True)
        n += _run(_run_tail_ref, tmp_path / f"s{seed}", spec, N, G)[0] == "refused"
    assert n >= 8


@pytest.mark.parametrize("seed", range(6))
def test_unsorted_and_cross_owner_record_files(tmp_path, seed):
    N, G = 2 + seed % 3, 1 + seed % 2
    spec = random_spec(2000 + seed, N=N, G=G, sort_files=False)
    a, b = both(tmp_path, spec, N, G)
    assert a[0] == "ok" and a == b


def test_empty_tail(tmp_path):
    spec = random_spec(7, N=3, G=1)
    a, b = both(tmp_path, spec, 3, 1, empty=True)
    assert a[0] == "ok" and a == b
    assert a[1]["counters4"] == {"records_in": 0, "consumed": 0, "parked": 0, "values": 0}


def test_no_records_at_all(tmp_path):
    spec = random_spec(8, N=2, G=1)
    spec["files"] = [b"", b""]
    a, b = both(tmp_path, spec, 2, 1)
    assert a[0] == "ok" and a == b


def test_duplicate_key_across_owners_is_refused(tmp_path):
    spec = random_spec(9, N=2, G=1)
    recs0 = list(iter_records(spec["files"][0]))
    recs1 = list(iter_records(spec["files"][1]))
    recs1 = sorted(recs1 + [recs0[0]], key=lambda r: r[0])
    spec["files"][1] = enc_records(recs1)
    a, b = both(tmp_path, spec, 2, 1)
    assert a == b == ("refused", "tail: duplicate key across owners")


def test_duplicate_key_within_one_file_is_refused(tmp_path):
    spec = random_spec(10, N=2, G=1)
    recs = list(iter_records(spec["files"][0]))
    spec["files"][0] = enc_records(recs + [recs[-1]])
    a, b = both(tmp_path, spec, 2, 1)
    assert a == b == ("refused", "tail: duplicate key across owners")


@pytest.mark.parametrize("cut", ["truncated", "trailing", "bad_utf8"])
def test_malformed_record_file_is_refused(tmp_path, cut):
    spec = random_spec(11, N=2, G=1)
    f = spec["files"][1]
    if cut == "truncated":
        spec["files"][1] = f[:-3]
    elif cut == "trailing":
        spec["files"][1] = f + b"\x00"
    else:
        recs = list(iter_records(f))
        k, p, _r = recs[0]
        raw = OR.encode_record(k, b"".join(d for d, _a in p), tuple(a for _d, a in p), "x")
        spec["files"][1] = raw[:-1] + b"\xff" + f[len(OR.enc_record(*recs[0])):]
    a, b = both(tmp_path, spec, 2, 1)
    assert a[0] == "refused" and a == b


def test_an_unregistered_member_fails_both(tmp_path):
    spec = random_spec(12, N=2, G=1)
    recs = list(iter_records(spec["files"][0]))
    k, p, r = recs[0]
    ghost = b"\x00\x01" + b"\x99" * 14                  # owner 0, registered nowhere
    spec["files"][0] = enc_records([(k, p + [(ghost, 1)], r)] + recs[1:])
    a, b = both(tmp_path, spec, 2, 1)
    assert a == ("failed", "KeyError")
    assert b[0] == "refused" and "registered nowhere" in b[1]


def test_values_of_trailing_nul_digests_are_written_whole(tmp_path):
    """The S16 trap: a tail-valued digest ending in NUL bytes must appear in
    values.tab with all 16 bytes, in byte order."""
    N, G = 2, 1
    d1 = b"\x00\x10" + b"\x05" * 6 + bytes(8)
    d2 = b"\x00\x10" + b"\x05" * 6 + bytes(7) + b"\x01"
    d3 = b"\x90\x00" + bytes(14)
    spec = {"regs": [[(d1, OR.U, None), (d2, OR.U, None)], [(d3, OR.U, None)]], "g0": [[], []],
            "layers": {"elim": None, 1: {0: {}, 1: {}}},
            "files": [enc_records([(b"\x00" * 15 + b"\x02", [(d1, 1)], "1/2"),
                                   (b"\x00" * 15 + b"\x03", [(d1, 1), (d2, 2)], "1")]),
                      enc_records([(b"\xf0" + bytes(15), [(d2, 1), (d3, 4)], "0")])]}
    a, b = both(tmp_path, spec, N, G)
    assert a[0] == "ok" and a == b
    vals = dict(OR.dec_values(b[1]["values.tab"]))
    assert vals == {d1: "1/2", d2: "1", d3: "-4"}


def test_wakeup_order_is_the_references(tmp_path):
    """A chain whose values arrive only through wake-ups in phase 2 (each record
    depends on the next one's value), across owners."""
    N, G = 2, 1
    ds = [bytes([0x00 if i % 2 == 0 else 0x90, i]) + bytes(14) for i in range(12)]
    regs = [[(d, OR.U, None) for d in ds if d[0] == 0x00], [(d, OR.U, None) for d in ds if d[0] == 0x90]]
    # x_i + x_{i+1} = 1 for i = 0..10 (two unknowns each: parked in phase 1), then x_11 / 2 = 3/2
    # in owner 1's file, examined last: every other value arrives through a phase-2 wake-up
    recs = [(bytes([0x10 + i]) + bytes(15), [(ds[i], 1), (ds[i + 1], 1)], "1") for i in range(11)]
    recs.append((b"\xfe" + bytes(15), [(ds[11], 2)], "3/2"))
    spec = {"regs": regs, "g0": [[], []], "layers": {"elim": None, 1: {0: {}, 1: {}}},
            "files": [enc_records(sorted(recs[:-1])), enc_records([recs[-1]])]}
    a, b = both(tmp_path, spec, N, G)
    assert a[0] == "ok" and a == b
    assert a[1]["counters4"] == {"records_in": 12, "consumed": 12, "parked": 0, "values": 12}
