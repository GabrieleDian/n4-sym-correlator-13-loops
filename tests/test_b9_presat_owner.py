"""barren_fibres B-9 -- H-0 in the owner-resident pipeline
(`scientific_log/barren_fibres/B9_DESIGN.md`, `B9_BUILD.md`), stages 1 and 2.

Stage 2 (round 0 with D0): barrier `d0` registers the D0 graphs through
their one-member rung records (step D0); barrier `r0` surveys them as
drivers (AV), enumerates the round-0 keys (R0K) and tests the union at
owner(key) (B0V). The slow tests judge the L = 8 leg against the frozen
revision-2 prediction (evidence/b9/wp1/predict_d0v2_L8.json).

Under `--presat`, a Phase-D sweep or a Phase-P round runs the steps AV
(`vsurvey`: the new drivers' surveys, each unopened orbit carrying the
driver's contribution v/sym) and BV (`vopen`: the contributions summed per
key; exactly the keys with a nonzero sum are opened). Invariant I0 makes
this the replay's `presat_noundec` policy.

Fast: the vrows format (B-9 plan WP-2: fixed-width rows, 62 B, 40 B since l13_memory M-4; round
trip, every truncation and malformed field refused), its sort key, the
vectorized checks (vrows, r0items) with a negative control per field, the
exact grouped sum against Fraction (both of its paths), the vectorized
`opened` probe, the spec fetch (a row pointing at another driver refused),
the roles and kinds of the new steps, the reclaim / ledger step patterns,
and the command line's refusals. Round 13 (2026-09-30): an entry embedded in
another entry's spec, a drivers file with a wrong count / truncation /
trailing bytes, a row of another drivers file or past its end at acceptance,
an int64-min numerator in the grouped sum, and a round-0 RHS numerator whose
negation could wrap -- each refused or summed exactly.
Slow (L = 8, three local shards):
  * the leg reproduces the FROZEN replay prediction
    (evidence/b9/wp1/predict_d0v2_L8.json, sha-pinned): every barrier's fresh
    records, the final opened count, the final system_sha; EXACT, census
    OK; the flag-off leg reproduces the standard four shas;
  * a shard SIGKILLed after its role files in D0, AV, R0K, B0V (round 0)
    and in a sweep's AV and BV is requeued, and the run reproduces the
    uninterrupted --presat shas;
  * a coordinator SIGKILLed inside the d0, the r0 and a sweep barrier
    (after its state) resumes to the same shas; a resume without the flag
    is refused;
  * round 13: a coordinator SIGKILLed right after r0's AV, r0's R0K and
    s1's AV were accepted (`--step-kill`), with and without --reclaim,
    resumes EXACT with those attempts adopted; judge v5 fails a hybrid
    certificate v4 passes, and a run.json with sweeps / exhaust / an
    unknown flag."""
import hashlib
import json
import os
import re
import subprocess
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sharded as sh  # noqa: E402


# ---------------------------------------------------------------- fast

def _raw_vrow(k, d, dt, num, den, src, idx):
    """A 40-byte row (l13_memory M-4) built WITHOUT the encoder's checks."""
    return k + bytes((src,)) + idx.to_bytes(4, "big") + sh._dt_pack(dt) + struct.pack("<ii", num, den) + d[:8]


def test_the_vrow_round_trips_and_every_truncation_or_malformed_field_is_refused():
    k, d = b"\x01" * 16, b"\x02" * 16
    e = sh.encode_vrow(k, d, (1, 2, (3, 4)), -17, 4, 3, 123456)
    assert len(e) == sh.VROW_SIZE == 40                     # 62 before l13_memory M-4
    got = list(sh.iter_run(e + sh.encode_vrow(d, k, (5, 6, (7, 8)), 1, 2, 0, 0), "vrows", 2))
    assert got[0] == (k, d[:8], (1, 2, (3, 4)), -17, 4, 3, 123456)
    for cut in range(1, len(e)):
        with pytest.raises(sh.ShardRefusal):
            list(sh.iter_run(e[:cut], "vrows"))
    with pytest.raises(sh.ShardRefusal):
        list(sh.iter_run(e, "vrows", 2))
    for num, den in ((0, 1), (2, 4), (1, 0), (1, -3)):          # zero, not reduced, den 0, den < 0
        with pytest.raises(ValueError):
            sh.encode_vrow(k, d, (1, 2, (3, 4)), num, den, 0, 0)
        raw = _raw_vrow(k, d, (1, 2, (3, 4)), num, den, 0, 0)
        with pytest.raises(sh.ShardRefusal):
            list(sh.iter_run(raw, "vrows"))


def test_the_vrow_sorts_like_the_triple_it_replaces():
    """l13_memory M-4: a vrow sorts by (key, src, idx, dtspec); with (src, idx)
    monotone in the driver's digest -- the AV layout -- that is the triple's
    (key, driver, dtspec)."""
    k, d1, d2, dt = b"\x09" * 16, b"\x08" * 16, b"\x0a" * 16, (1, 2, (3, 4))
    v1, v2 = (k, d1[:8], dt, 3, 2, 0, 3), (k, d2[:8], dt, 3, 2, 0, 4)         # d1 < d2: entries 3, 4
    t1, t2 = (k, d1, dt, b"SPEC"), (k, d2, dt, b"SPEC")
    assert sh.sort_key_of("vrows", v1) == (k, 0, 3, sh._dt_pack(dt))
    assert (sh.sort_key_of("vrows", v1) < sh.sort_key_of("vrows", v2)) and \
        (sh.sort_key_of("triples", t1) < sh.sort_key_of("triples", t2))


def _rows(entries):
    return b"".join(sh.encode_vrow(*e) for e in entries)


def test_the_vectorized_vrows_check_accepts_a_sorted_run_and_refuses_every_bad_field():
    k1, k2, d1, d2 = b"\x01" * 16, b"\x02" * 16, b"\xa1" * 16, b"\xa2" * 16
    dt = (1, 2, (3, 4))
    good = [(k1, d1, dt, 1, 2, 0, 0), (k1, d2, dt, -1, 2, 1, 40), (k2, d1, dt, 3, 4, 0, 0)]
    rows = sh.vrows_check(_rows(good), 2, 3, "t")
    assert rows.shape == (3, 40)
    with pytest.raises(sh.ShardRefusal, match="whole number"):
        sh.vrows_check(_rows(good)[:-1], 2, None, "t")
    with pytest.raises(sh.ShardRefusal, match="declared"):
        sh.vrows_check(_rows(good), 2, 4, "t")
    with pytest.raises(sh.ShardRefusal, match="strictly increasing"):
        sh.vrows_check(_rows([good[1], good[0], good[2]]), 2, 3, "t")         # unsorted
    with pytest.raises(sh.ShardRefusal, match="strictly increasing"):
        sh.vrows_check(_rows([good[0], good[0]]), 2, 2, "t")                  # duplicate
    with pytest.raises(sh.ShardRefusal, match="outside"):
        sh.vrows_check(_rows(good), 1, 3, "t")                                # src 1 of 1 file
    for num, den in ((2, 4), (0, 1), (1, 0), (1, -2)):
        bad = _raw_vrow(k1, d1, (1, 2, (3, 4)), num, den, 0, 0)
        with pytest.raises(sh.ShardRefusal):
            sh.vrows_check(bad, 2, 1, "t")


def test_the_vectorized_r0items_check_refuses_a_zero_sym_and_a_repeated_key():
    a, b = sh.encode_r0item(b"\x01" * 16, 5, 2, 1, 2, 3), sh.encode_r0item(b"\x02" * 16, 6, 1, 1, 2, 3)
    assert sh.r0items_check(a + b, 2, "t").shape == (2, 25)
    with pytest.raises(sh.ShardRefusal, match="sym 0"):
        sh.r0items_check(sh.encode_r0item(b"\x01" * 16, 5, 0, 1, 2, 3), 1, "t")
    for bad in (b + a, a + a):
        with pytest.raises(sh.ShardRefusal, match="strictly increasing"):
            sh.r0items_check(bad, 2, "t")


def test_the_exact_grouped_sum_equals_fraction_on_both_of_its_paths():
    """B-9 plan WP-2: group_nonzero is exact -- its integer path (a common
    denominator) and its Fraction fallback (forced by a huge denominator)
    both agree with a plain Fraction sum on random groups, cancellations
    included."""
    import random
    from fractions import Fraction
    import numpy as np
    rng = random.Random(7)
    for trial in range(40):
        groups, num, den = [], [], []
        for _g in range(rng.randint(1, 30)):
            n = rng.randint(1, 6)
            fr = [Fraction(rng.choice([-1, 1]) * rng.randint(1, 14), rng.randint(1, 16)) for _ in range(n)]
            if rng.random() < 0.4:                              # force an exact cancellation
                fr.append(-sum(fr, Fraction(0)))
                fr = [f for f in fr if f != 0] or [Fraction(1)]
            if trial % 5 == 0:                                  # the fallback path
                fr.append(Fraction(1, 2 ** 61 - 1))
                fr.append(Fraction(-1, 2 ** 61 - 1))
            groups.append(len(num))
            num += [f.numerator for f in fr]
            den += [f.denominator for f in fr]
        starts = np.array(groups, np.int64)
        got = sh.group_nonzero(starts, np.array(num, np.int64), np.array(den, np.int64))
        bounds = groups + [len(num)]
        want = [sum((Fraction(num[i], den[i]) for i in range(bounds[g], bounds[g + 1])), Fraction(0)) != 0
                for g in range(len(groups))]
        assert got.tolist() == want


def test_the_vectorized_opened_probe_equals_contains_many_and_the_own_part_refuses_a_foreign_key():
    import random
    import numpy as np
    rng = random.Random(3)
    N = 4
    keys = sorted({bytes(rng.randrange(256) for _ in range(16)) for _ in range(400)})
    parts = []
    for o in range(N):
        mine = [k for k in keys if sh.owner(k, N) == o]
        parts.append((b"".join(mine), len(mine)))
    skp = sh.SortedKeyParts(parts, len(keys), N)
    probe = keys[::3] + [bytes(rng.randrange(256) for _ in range(16)) for _ in range(200)]
    q = np.frombuffer(b"".join(probe), np.uint8).reshape(-1, 16)
    assert skp.contains_rows(q).tolist() == skp.contains_many(probe)
    own = sh.OwnOpenedPart(*parts[1], 1, N)
    mine = [k for k in probe if sh.owner(k, N) == 1]
    qm = np.frombuffer(b"".join(mine), np.uint8).reshape(-1, 16)
    assert own.contains_rows(qm).tolist() == own.contains_many(mine)
    with pytest.raises(sh.ShardRefusal, match="another owner"):
        own.contains_rows(q)


def test_a_stale_key_is_refused_even_when_balanced_and_a_balanced_key_is_not_opened():
    import numpy as np
    k1, k2, k3 = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
    d1, d2, dt = b"\xa1" * 16, b"\xa2" * 16, (1, 2, (3, 4))
    # l13_memory M-4: d1 < d2 are entries 0 and 1 of drivers file 0
    rows = sh.vrows_check(_rows([(k1, d1, dt, 1, 2, 0, 0), (k1, d2, dt, -1, 2, 0, 1),     # balanced
                                 (k2, d1, dt, 1, 3, 0, 0), (k2, d2, dt, 1, 3, 0, 1),      # 2/3: opened
                                 (k3, d2, dt, -7, 4, 0, 1)]), 1, 5, "t")                   # opened
    st = sh.group_starts(rows)
    fail = sh.group_nonzero(st, sh.vrow_num(rows), sh.vrow_den(rows))
    assert fail.tolist() == [False, True, True]
    # the row a key opens through is its SMALLEST (key, driver, dtspec) row
    assert rows[st[fail]][0, 32:40].tobytes() == d1[:8]
    skp = sh.SortedKeyParts([(k1, 1)], 1, 1)
    with pytest.raises(sh.ShardRefusal, match="stale"):
        sh.refuse_stale(skp, np.ascontiguousarray(rows[st, :16]), "offered")


def test_the_spec_fetch_reads_the_named_entry_and_refuses_another_driver(tmp_path):
    import numpy as np
    d1, d2, k = b"\xa1" * 16, b"\xa2" * 16, b"\x01" * 16
    blob = sh.encode_driver(d1, b"SPEC-ONE") + sh.encode_driver(d2, b"SPEC-TWO!")
    (tmp_path / "drivers_shard0.bin").write_bytes(blob)
    f = {"name": "drivers_shard0.bin", "sha": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "count": 2}
    dv = {"dir": str(tmp_path), "files": [f]}
    # l13_memory M-4: the row names d2 by its entry INDEX (1) and its digest prefix
    rows = sh.vrows_check(_rows([(k, d2, (1, 2, (3, 4)), 1, 2, 0, 1)]), 1, 1, "t")
    assert sh.fetch_specs(rows, dv) == [(k, b"SPEC-TWO!", (1, 2, (3, 4)))]
    wrong = sh.vrows_check(_rows([(k, d2, (1, 2, (3, 4)), 1, 2, 0, 0)]), 1, 1, "t")    # index of d1
    with pytest.raises(sh.ShardRefusal, match="the row's prefix"):
        sh.fetch_specs(wrong, dv)
    far = sh.vrows_check(_rows([(k, d2, (1, 2, (3, 4)), 1, 2, 0, 10 ** 6)]), 1, 1, "t")
    with pytest.raises(sh.ShardRefusal, match="past its"):
        sh.fetch_specs(far, dv)
    bad = dict(dv, files=[dict(f, sha="0" * 64)])
    with pytest.raises(sh.ShardRefusal):
        sh.fetch_specs(rows, bad)
    st = {}
    sh.fetch_specs(rows, dv, stats=st)
    assert st["spec_files_scanned"] == 1 and st["spec_entries_scanned"] == 2 and st["spec_fetch_s"] >= 0


def test_the_spec_fetch_refuses_an_entry_embedded_in_another_entrys_spec(tmp_path):
    """Round 13, finding 2 (the reviewer's reproduction): a one-entry drivers file whose
    spec EMBEDS a well-formed entry of driver H; a row for H at offset 18 -- inside
    the outer spec -- decodes to H, and the WP-2 fetch returned the embedded bytes.
    Only an entry START is accepted now. l13_memory M-4: a row names an entry by its
    INDEX, which always lands on a start, so the embedded H is unreachable: a row for
    H at index 0 names `outer` and its prefix refuses it, index 1 is past the file."""
    H, outer, k = b"\xb7" * 16, b"\xa0" * 16, b"\x01" * 16
    inner = sh.encode_driver(H, b"NOT-A-TOP-LEVEL-SPEC")
    blob = sh.encode_driver(outer, inner)
    (tmp_path / "drivers_shard0.bin").write_bytes(blob)
    f = {"name": "drivers_shard0.bin", "sha": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "count": 1}
    dv = {"dir": str(tmp_path), "files": [f]}
    assert sh.decode_driver(blob, 18)[:2] == (H, b"NOT-A-TOP-LEVEL-SPEC")      # the trap is real
    row = sh.vrows_check(_rows([(k, H, (1, 2, (3, 4)), 1, 2, 0, 0)]), 1, 1, "t")
    with pytest.raises(sh.ShardRefusal, match="the row's prefix"):
        sh.fetch_specs(row, dv)
    row = sh.vrows_check(_rows([(k, H, (1, 2, (3, 4)), 1, 2, 0, 1)]), 1, 1, "t")
    with pytest.raises(sh.ShardRefusal, match="past its"):
        sh.fetch_specs(row, dv)
    top = sh.vrows_check(_rows([(k, outer, (1, 2, (3, 4)), 1, 2, 0, 0)]), 1, 1, "t")
    assert sh.fetch_specs(top, dv) == [(k, inner, (1, 2, (3, 4)))]


def test_the_drivers_file_walk_refuses_a_wrong_count_a_truncation_and_trailing_bytes():
    blob = sh.encode_driver(b"\xa1" * 16, b"ONE") + sh.encode_driver(b"\xa2" * 16, b"TWO!")
    assert sh.driver_entry_starts(blob, 2, "t").tolist() == [0, 21]
    for bad, cnt, why in ((blob, 3, "2 entries, 3 declared"), (blob, 1, "more than"),
                          (blob + b"\x00", 2, "more than"), (blob + b"\x00", 3, "truncated driver header"),
                          (blob[:-1], 2, "past EOF"), (blob + b"\x00" * 18, 2, "more than")):
        with pytest.raises(sh.ShardRefusal, match=why):
            sh.driver_entry_starts(bad, cnt, "t")
    assert sh.driver_entry_starts(b"", 0, "t").tolist() == []


def test_the_acceptance_refuses_a_row_of_another_drivers_file_or_past_its_end():
    """Round 13, finding 11: the coordinator knows the producing shard and its
    drivers file, so every AV row's src must be that shard and its entry header
    must lie inside that file. l13_memory M-4: its entry INDEX must be below the
    file's entry count (`idx_end`, in place of the byte offset's `off_end`)."""
    k, d, dt = b"\x01" * 16, b"\xa1" * 16, (1, 2, (3, 4))
    B = 1000                                                    # the drivers file's entry count
    ok = _rows([(k, d, dt, 1, 2, 0, B - 1)])
    assert sh.vrows_check(ok, 2, 1, "t", src_eq=0, idx_end=B).shape == (1, 40)
    with pytest.raises(sh.ShardRefusal, match="not its producer"):
        sh.vrows_check(_rows([(k, d, dt, 1, 2, 1, 0)]), 2, 1, "t", src_eq=0, idx_end=B)
    with pytest.raises(sh.ShardRefusal, match="runs past"):
        sh.vrows_check(_rows([(k, d, dt, 1, 2, 0, B)]), 2, 1, "t", src_eq=0, idx_end=B)
    with pytest.raises(sh.ShardRefusal, match="runs past"):
        sh.vrows_check(_rows([(k, d, dt, 1, 2, 0, 0)]), 2, 1, "t", src_eq=0, idx_end=0)
    # the coordinator's wiring: the producing shard and its drivers count from the task it holds
    task = json.dumps({"payload": {"drivers": {"name": "drivers_shard1.bin", "count": B}}}).encode()
    sh.accept_role_bytes(_rows([(k, d, dt, 1, 2, 1, B - 1)]), "vrows", 1, "t", 2, task, 1)
    with pytest.raises(sh.ShardRefusal, match="not its producer"):
        sh.accept_role_bytes(_rows([(k, d, dt, 1, 2, 0, 0)]), "vrows", 1, "t", 2, task, 1)
    with pytest.raises(sh.ShardRefusal, match="runs past"):
        sh.accept_role_bytes(_rows([(k, d, dt, 1, 2, 1, B)]), "vrows", 1, "t", 2, task, 1)


def test_the_grouped_sum_takes_the_exact_path_for_an_int64_min_numerator():
    """Round 13, finding 1: np.abs(-2**63) is -2**63, so an int64-min numerator
    did not count in WP-2's bound; when every OTHER term is small the bound
    passed and the int64 path wrapped. The bound now uses the magnitude in
    Python integers, so such a numerator takes the Fraction path.
    Amended 2026-09-30 after mutation M7 was NOT caught: the pre-registered
    case [-2**63, -2**62, -2**62] is not a control -- its other terms already
    push WP-2's bound past 2**62, so the WP-2 code answers it correctly too.
    The two cases marked WP-2 WRONG below were run on the WP-2 build
    (bf_b9w2_wt) and get the wrong answer there."""
    import numpy as np
    M = -2 ** 63
    one = np.array([0], np.int64)
    # the pre-registered cases (true on both builds; kept as plain exactness checks)
    assert sh.group_nonzero(one, np.array([M, -2 ** 62, -2 ** 62], np.int64), np.ones(3, np.int64)).tolist() == [True]
    assert sh.group_nonzero(one, np.array([M, 2 ** 62, 2 ** 62], np.int64), np.ones(3, np.int64)).tolist() == [False]
    # WP-2 WRONG: -2**63 - 2**63 = -2**64 wrapped to 0 ("balanced")
    assert sh.group_nonzero(one, np.array([M, M], np.int64), np.ones(2, np.int64)).tolist() == [True]
    # WP-2 WRONG: the lcm 2 scales the lone -2**63 to -2**64, wrapped to 0
    two = np.array([0, 1], np.int64)
    assert sh.group_nonzero(two, np.array([M, 1], np.int64), np.array([1, 2], np.int64)).tolist() == [True, True]


def test_the_reclaim_refuses_the_chain_shape_that_would_strand_a_k_slice():
    """Round 14, finding 5: a K-publishing close after two K-less closes, with an older K slice
    before them, would leave that slice unreclaimed for ever (the two-closes-back rule skips it
    while it is live and never looks at it again). Unreachable today; refused, not handled."""
    import owner_reclaim as RC
    K, n = True, False
    for shape, want in (([K, K, K], False), ([K, n, K], False), ([K, K, n], False), ([K, n, n], False),
                        ([K, K, n, n], False), ([K, n, n, K], True), ([K, n, n, n, K], True),
                        ([n, n, n, K], False), ([K, n, K, n, n], False), ([K, n, K, n, n, K], True)):
        assert RC.strands_k_slice(shape) is want, shape


def test_the_round0_rhs_refuses_a_numerator_whose_negation_could_wrap():
    """Round 13, finding 1: -np.array([-2**63]) wrapped to -2**63 in the r0 RHS."""
    import numpy as np
    inv, syms = np.array([0, 0], np.int64), np.array([1, 3], np.uint16)
    for bad in (-2 ** 63, 2 ** 62, -2 ** 62, 2 ** 70):
        with pytest.raises(sh.ShardRefusal, match="2\\*\\*62"):
            sh.r0_rhs([bad], [1], inv, syms, 11)
    rn, rd = sh.r0_rhs([-(2 ** 62 - 1)], [5], inv, syms, 11)
    assert rn.tolist() == [2 ** 62 - 1] * 2 and rd.tolist() == [5, 15]
    with pytest.raises(sh.ShardRefusal, match="denominator"):
        sh.r0_rhs([1], [2 ** 47], inv, syms, 11)
    assert [len(x) for x in sh.r0_rhs([], [], np.zeros(0, np.int64), np.zeros(0, np.uint16), 11)] == [0, 0]


def test_the_r0item_round_trips_and_every_truncation_is_refused():
    k = bytes(range(16))
    e = sh.encode_r0item(k, 123456, 48, 3, 7, 11)
    assert list(sh.iter_run(e, "r0items", 1)) == [(k, 123456, 48, 3, 7, 11)]
    for cut in range(1, len(e)):
        with pytest.raises(sh.ShardRefusal):
            list(sh.iter_run(e[:cut], "r0items"))


def test_the_stage2_round0_steps_have_their_own_kinds_and_roles():
    assert (sh.kind_of_step("D0"), sh.kind_of_step("R0K"), sh.kind_of_step("B0V")) == \
        ("d0pull", "r0keys", "r0open")
    assert sh.roles_for("d0pull", 2) == sh.roles_for("pull", 2)
    assert sh.roles_for("r0keys", 2) == ["to0.r0items", "to1.r0items"]
    assert sh.roles_for("r0open", 2) == sh.roles_for("open", 2)
    assert "scripts/rung_parents.py" in sh.SOURCE_FILES
    import owner_resident as OR
    assert OR.disc_of("d0") == 254 and OR.disc_of("r0") == 0


def test_the_new_steps_have_their_own_kinds_and_roles_and_the_old_are_unchanged():
    assert sh.kind_of_step("AV") == "vsurvey" and sh.kind_of_step("BV") == "vopen"
    assert sh.kind_of_step("A") == "survey" and sh.kind_of_step("B") == "open"
    assert sh.roles_for("vsurvey", 3) == ["to0.vrows", "to1.vrows", "to2.vrows"]
    assert sh.roles_for("vopen", 3) == sh.roles_for("open", 3)
    assert sh.roles_for("survey", 3) == ["to0.triples", "to1.triples", "to2.triples"]
    assert sh.role_kind("to2.vrows") == "vrows"


def test_the_reclaim_and_the_ledger_accept_the_new_steps():
    import owner_bytes_ledger as LG
    import owner_reclaim as RC
    for st in ("AV", "BV", "D0", "R0K", "B0V", "A", "B", "pull", "R", "C3", "tail"):
        assert RC._ATTEMPT_STEP_RE.match(st), st
        assert LG._STEP_RE.match(st), st
    for st in ("AVX", "V", "BVV"):
        assert not RC._ATTEMPT_STEP_RE.match(st), st


@pytest.mark.parametrize("extra,why", [
    (["--presat=yes"], "takes no value"),
    # round-12 S1: Phase P and the census are required under --presat
    (["--presat", "--emit=E"], "no --post-s-sweep"),
    (["--presat", "--post-s-sweep"], "no --emit"),
    (["--presat", "--post-s-sweep", "--emit=E", "--no-census"], "no --emit or --no-census"),
    (["--presat", "--post-s-sweep", "--emit=E", "--diag-unswept"], "--diag-unswept"),
    # round-12 S2: a negative budget is refused in every mode
    (["--budget=-1"], "--budget=B needs an integer B >= 0"),
    (["--presat", "--post-s-sweep", "--emit=E", "--budget=-3"], "--budget=B needs an integer B >= 0"),
    # B-9 WP-3, l13_memory ST: any barrier is a stop point, nothing else is; the audit needs --presat
    (["--stop-after=s0"], "is not a stop point"),
    (["--presat-audit"], "needs --presat"),
])
def test_the_command_line_refuses_presat_misuse(extra, why, tmp_path):
    import owner_pipeline as op
    extra = [a.replace("--emit=E", f"--emit={tmp_path / 'e.tsv'}") for a in extra]
    with pytest.raises(SystemExit) as e:
        op.main(["8", "--shards=2", f"--shard-dir={tmp_path / 'x'}"] + extra)
    assert "refuse" in str(e.value) and why in str(e.value), str(e.value)


def test_presat_is_refused_at_l_6(tmp_path):
    import owner_pipeline as op
    with pytest.raises(SystemExit) as e:
        op.main(["6", "--shards=2", f"--shard-dir={tmp_path / 'x'}", "--presat", "--post-s-sweep",
                 f"--emit={tmp_path / 'e.tsv'}"])
    assert "refuse" in str(e.value) and "L = 6" in str(e.value)


# round-12 S10 / S9: the per-key selection, its refusals, and negative controls
def test_the_constructor_refuses_a_budget_or_sweep_count_the_cli_would_refuse(tmp_path):
    """B-9 plan WP-1: validated at the constructor boundary too, before anything is
    loaded or created -- no caller can build a run the command line refuses."""
    import owner_pipeline as OP
    for kw, why in (({"budget": -1}, "budget must be an integer >= 0"),
                    ({"budget": True}, "budget must be an integer >= 0"),
                    ({"budget": 1.0}, "budget must be an integer >= 0"),
                    ({"sweeps": 0}, "sweeps must be an integer >= 1")):
        with pytest.raises(SystemExit, match=why):
            OP.OwnerRun(8, 3, str(tmp_path / "never"), **kw)
        assert not (tmp_path / "never").exists()


def test_a_row_present_in_two_inbound_files_is_refused(tmp_path):
    k, d, dt = b"\x05" * 16, b"\xa1" * 16, (1, 2, (3, 4))
    blob = _rows([(k, d, dt, 1, 2, 0, 0)])
    ins = []
    for j in range(2):
        (tmp_path / f"a{j}").mkdir()
        (tmp_path / f"a{j}" / "to0.vrows").write_bytes(blob)
        ins.append({"dir": str(tmp_path / f"a{j}"), "name": "to0.vrows", "sha": hashlib.sha256(blob).hexdigest(),
                    "bytes": len(blob), "count": 1})
    with pytest.raises(sh.ShardRefusal, match="duplicate vrow"):
        sh.load_vrows(ins, 1)
    assert len(sh.load_vrows(ins[:1], 1)[0]) == 1


def test_a_duplicate_or_disordered_driver_is_refused():
    a, b = b"\x01" * 16, b"\x02" * 16
    sh.require_strict_drivers([a, b], "t")
    for bad in ([a, a], [b, a]):
        with pytest.raises(sh.ShardRefusal, match="strictly increasing"):
            sh.require_strict_drivers(bad, "t")


# ---------------------------------------------------------------- slow

slow = pytest.mark.slow
needs_data = pytest.mark.skipif(not (__import__("packed_input").PACKED_DIR / "loop_7.pkl0").exists(),
                                reason="needs PACKED_DIR/loop_7.pkl0 (l13_memory M-5: data/packed_loops_c1)")
SHAS_RE = re.compile(r"^SHAS: system (\w+) content (\w+) status (\w+) values (\w+)$", re.M)
STD_L8 = ("fddab099f0b5c4eb", "1a313e18648c1fde", "60da70935b7c3191", "4a3ac2530ca0f3d2")


def _env(tmp_path):
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BOOTSTRAP_RULES_", "PIPELINE_"))}
    env.pop("PYTHONOPTIMIZE", None)
    return dict(env, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0",
                BOOTSTRAP_RULES_OUT_DIR=str(tmp_path / "artifacts"),
                BOOTSTRAP_RULES_RECORDS_ROOT=str(tmp_path / "records"))


def _run(tmp_path, tag, *extra, resume=False, expect_ok=True, env_extra=None):
    env = dict(_env(tmp_path), **(env_extra or {}))
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "owner_pipeline.py"), "8", "--shards=3",
           "--shard-procs=1", "--procs=3", "--shard-launcher=local", "--post-s-sweep",
           f"--shard-dir={tmp_path / tag}", f"--emit={tmp_path / (tag + '.tsv')}", f"--out-tag={tag}",
           *extra] + (["--resume"] if resume else [])
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    if expect_ok:
        assert p.returncode == 0 and "P(L) EXACT" in p.stdout, (p.stdout + p.stderr)[-3000:]
    return p


def _shas(p):
    return SHAS_RE.search(p.stdout).groups()


@slow
@needs_data
@pytest.mark.parametrize("where", ["d0.D0", "r0.AV", "r0.R0K", "r0.B0V", "s1.AV", "s1.BV"])
def test_presat_l8_a_killed_shard_is_requeued_and_the_shas_hold(tmp_path, where):
    ref = _shas(_run(tmp_path, "ref", "--presat"))
    k = _run(tmp_path, "k", "--presat", f"--shard-kill={where},1")
    assert _shas(k) == ref
    tag, step = where.split(".")
    rnd = {"d0": "round000_d0", "r0": "round001_r0", "s1": "round002_s1"}[tag]
    assert (tmp_path / "k" / rnd / step / "shard1.a1").is_dir(), "no requeued attempt"


@slow
@needs_data
@pytest.mark.parametrize("point", ["round000_d0", "round001_r0", "round003_s2"])
def test_presat_l8_a_coordinator_crash_inside_a_presat_barrier_resumes_to_the_same_shas(tmp_path, point):
    ref = _shas(_run(tmp_path, "ref", "--presat"))
    crash = _run(tmp_path, "c", "--presat", f"--reclaim-kill={point}.after-state", expect_ok=False)
    assert crash.returncode != 0 and f"KILL POINT {point}.after-state" in crash.stdout
    (tmp_path / "c" / "coordinator.lock").unlink()      # what its SIGKILL left; a human removes it
    res = _run(tmp_path, "c", "--presat", resume=True)
    if point != "round000_d0":
        # a crash inside the FIRST barrier leaves no closed barrier to adopt
        assert "ADOPTED" in res.stdout
    assert _shas(res) == ref
    # a resume without the flag is refused: the flag is in the run identity
    (tmp_path / "c" / "coordinator.lock").unlink(missing_ok=True)
    bad = _run(tmp_path, "c", resume=True, expect_ok=False)
    assert bad.returncode != 0


@slow
@needs_data
def test_presat_l8_a_resume_under_another_budget_is_refused_and_the_ledger_agrees(tmp_path):
    """B-9 plan WP-1 (both planners found it): --budget shapes the result but was not in
    the run identity, so a resume under another budget was accepted. Now it is refused
    (and a resume under the same budget is EXACT). And CLOSED.bytes counts the values
    files with the drivers, so the ledger agrees with every barrier's bytes block."""
    import owner_bytes_ledger as LG
    ref = _run(tmp_path, "ref", "--presat")
    flags = json.loads((tmp_path / "ref" / "run.json").read_text())["flags"]
    assert "budget" not in flags and "sweeps" not in flags and "exhaust" not in flags   # defaults: byte-unchanged
    led = LG.Ledger(tmp_path / "ref")
    led.build()
    agree = {r["name"] if "name" in r else i: r["closed_bytes_agree"]["equal"]
             for i, r in enumerate(led.rounds) if "closed_bytes_agree" in r}
    assert agree and all(agree.values()), agree
    crash = _run(tmp_path, "c", "--presat", "--reclaim-kill=round003_s2.after-state", expect_ok=False)
    assert crash.returncode != 0
    (tmp_path / "c" / "coordinator.lock").unlink()
    bad = _run(tmp_path, "c", "--presat", "--budget=0", resume=True, expect_ok=False)
    assert bad.returncode != 0 and "describes a different run" in (bad.stdout + bad.stderr), (bad.stdout + bad.stderr)[-2000:]
    assert "flags" in (bad.stdout + bad.stderr)
    (tmp_path / "c" / "coordinator.lock").unlink(missing_ok=True)
    res = _run(tmp_path, "c", "--presat", resume=True)
    assert _shas(res) == _shas(ref)


def _rounds(run_dir):
    return sorted(p.name for p in run_dir.iterdir() if re.fullmatch(r"round\d{3}_\w+", p.name))


@slow
@needs_data
def test_presat_l8_the_closure_audit_refuses_when_drivers_are_left_out(tmp_path):
    """B-9 WP-3, the audit's negative control: with the first driver of every owner left
    out of the audit's survey (a test hook), keys no longer balance -> the run REFUSES
    before certify, with no certificate."""
    bad = _run(tmp_path, "n", "--presat", "--presat-audit", expect_ok=False,
               env_extra={"BOOTSTRAP_RULES_TEST_AUDIT_DROP": "first"})
    out = bad.stdout + bad.stderr
    assert bad.returncode != 0 and "TEST HOOK" in out and "fail the final test" in out, out[-2000:]
    assert re.search(r"[1-9][\d,]* FAIL", out)
    assert not (tmp_path / "n" / "CERTIFIED.json").exists()
    # round 14, finding 4: the hook is in the run identity, where every judge refuses an unknown flag
    assert json.loads((tmp_path / "n" / "run.json").read_text())["flags"]["test_audit_drop"] == "first"


