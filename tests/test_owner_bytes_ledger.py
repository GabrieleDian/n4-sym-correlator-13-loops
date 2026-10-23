"""reclaim_transaction RC-1: `scripts/owner_bytes_ledger.py` reads a run
directory's manifests, never `du`, and its figures are exact on a synthetic
run whose every byte is known."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import owner_bytes_ledger as obl  # noqa: E402
import sharded as sh  # noqa: E402


def _attempt(d, roles, schema="executor", extra_segment=None):
    """An attempt directory with the given {role: bytes} and a manifest in one of
    the two schemas the pipeline writes."""
    d.mkdir(parents=True)
    per = {}
    for name, n in roles.items():
        data = os.urandom(n)
        (d / name).write_bytes(data)
        per[name] = {"bytes": n, "count": n // 16, "sha256": sh.sha256_bytes(data)}
    if schema == "executor":
        m = {"format_version": 3, "task_sha": "x" * 64,
             "attempt": {"attempt": 0, "engine": "pure", "loop": 7},
             "projection": {"counters": {"records": 1}, "kpath_counts": {}, "roles": per}}
    else:
        m = {"files": {k: {"sha": v["sha256"], "bytes": v["bytes"], "count": v["count"]} for k, v in per.items()},
             "counters": {}, "kind": "K"}
    (d / "manifest.json").write_bytes(sh.json_dumps_canonical(m).encode())
    return sum(roles.values()), len(sh.json_dumps_canonical(m).encode())


def test_alloc_model_matches_the_measured_points():
    # measured on DUST 2026-09-20 (docstring of the module)
    for size, charged in ((0, 0), (55, 512), (2084, 512), (3952, 512), (3977, 131072), (5603, 131072), (20288, 131072),
                          (596528, 655360), (1112301, 1179648), (21102660, 21233664)):
        assert obl.alloc_of(size) == charged, size


def test_ledger_is_exact_on_a_synthetic_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"loop": 7, "N": 2}))
    expect_apparent = 0
    r0 = run / "round000_r0"
    # producers (executor schema), owner steps (executor schema), K (owner schema)
    a, m = _attempt(r0 / "pull" / "shard0.a0", {"to0.records": 1000, "to1.records": 3000, "to0.inserts": 0, "to1.inserts": 10})
    expect_apparent += a + m
    a, m = _attempt(r0 / "pull" / "shard1.a0", {"to0.records": 5000, "to1.records": 0, "to0.inserts": 7, "to1.inserts": 9})
    expect_apparent += a + m
    a, m = _attempt(r0 / "R" / "shard0.a0", {"records.bin": 140000, "refs.bin": 16})
    expect_apparent += a + m
    a, m = _attempt(r0 / "K" / "shard0.a0", {"registry.tab": 28, "opened.keys": 200000}, schema="owner")
    expect_apparent += a + m
    # an orphan (no manifest) and the small coordinator files, by stat
    (r0 / "R" / "shard1.a0").mkdir()
    (r0 / "R" / "shard1.a0" / "records.bin").write_bytes(b"z" * 777)
    expect_apparent += 777
    for name, n in (("task_shard0.json", 300), ("issued_shard0.a0.json", 50), ("merge.json", 1200), ("log_shard0.a0.txt", 12)):
        (r0 / "R" / name).write_bytes(b"q" * n)
        expect_apparent += n
    (r0 / "A").mkdir()
    (r0 / "A" / "drivers_shard0.bin").write_bytes(b"d" * 4096)
    expect_apparent += 4096
    # the state snapshot, from its manifest
    st = r0 / "state"
    st.mkdir()
    (st / "known.keys").write_bytes(b"k" * 160)
    (st / "opened.keys").write_bytes(b"o" * 320)
    smf = {"format_version": 3, "known.keys": {"bytes": 160, "n_known": 10, "sha256": "a"},
           "opened.keys": {"bytes": 320, "n_opened": 20, "sha256": "b"}}
    smf_b = sh.json_dumps_canonical(smf).encode()
    (st / "manifest.json").write_bytes(smf_b)
    expect_apparent += 160 + 320 + len(smf_b)
    # segments named by CLOSED.json (their bytes come from the ledger entry, not a stat)
    seg = run / "segments" / "round000_r0" / "C1"
    seg.mkdir(parents=True)
    (seg / "owner0.stream").write_bytes(b"s" * 5000)
    closed = {"kind": "CLOSED", "closed_version": 2, "barrier": "round000_r0",
              "segments": [{"path": "segments/round000_r0/C1/owner0.stream", "bytes": 5000, "sha": "c", "owner": 0, "step": "C1"}],
              "bytes": {"attempts": {"pull": 1000 + 3000 + 10 + 5000 + 7 + 9, "R": 140016, "K": 200028},
                        "drivers": 4096, "state": 480, "segments": 5000, "total": 0}}
    closed["bytes"]["total"] = sum(closed["bytes"]["attempts"].values()) + 4096 + 480 + 5000
    cb = sh.json_dumps_canonical(closed).encode()
    (r0 / "CLOSED.json").write_bytes(cb)
    expect_apparent += 5000 + len(cb)
    # a second, unclosed round with only a state and an X attempt
    r1 = run / "round001_X"
    (r1 / "state").mkdir(parents=True)
    a, m = _attempt(r1 / "X" / "shard0.a0", {"emit.tsv": 9999})
    expect_apparent += a + m

    out = obl.Ledger(run).build()
    # directories are counted too (du does); the files alone are the expected bytes
    assert out["total"]["apparent"] - out["directories"]["apparent"] == expect_apparent + os.path.getsize(run / "run.json")
    assert out["directories"]["n"] >= 12 and out["directories"]["alloc"] > 0
    # the roles, the rounds and the top level are three partitions of the same total
    assert out["total"]["alloc"] == sum(v["alloc"] for v in out["by_round"].values()) + out["genesis"]["alloc"] + sum(v["alloc"] for v in out["top"].values())
    assert out["total"]["alloc"] == sum(v["alloc"] for v in out["by_role"].values())
    kstep = out["rounds"][0]["steps"]["K"]
    k0 = kstep["attempts"]["shard0.a0"]
    assert k0["roles_apparent"] == 200028 and kstep["attempts_total"]["apparent"] == k0["apparent"] > 200028
    assert out["by_role"]["K"]["apparent"] == kstep["total"]["apparent"] == k0["apparent"] + kstep["directories"]["apparent"]
    assert out["rounds"][0]["steps"]["R"]["orphans"]["shard1.a0"]["apparent"] == 777
    assert out["rounds"][0]["steps"]["R"]["small_files"] == 4
    st0 = out["rounds"][0]["state"]
    assert st0["apparent"] - st0["files"]["."]["apparent"] == 480 + len(smf_b)
    seg = out["rounds"][0]["segments"]          # one segment of 5000 B (from CLOSED.json) + the segment directories
    assert seg["n"] == 1 and seg["apparent"] >= 5000 and seg["alloc"] >= obl.alloc_of(5000)
    assert out["rounds"][0]["closed"] and out["rounds"][1]["closed"] is False
    # the coordinator's bytes block is cross-checked and agrees
    assert out["closed_bytes_blocks"]["round000_r0"]["equal"], out["closed_bytes_blocks"]
    # the reclaim simulation: after r0 closes, exactly its attempts' role files and its state
    # files are gone (no slice two back yet); everything else of the round stays
    sim = out["reclaim_sim"]
    t = sim["timeline"][0]
    r0s = out["rounds"][0]["steps"]
    roles = sum(v["roles_alloc"] for st in ("pull", "R", "K") for v in r0s[st]["attempts"].values())
    assert t["attempts_reclaimed"] == roles - sum(v["roles_alloc"] for v in r0s["K"]["attempts"].values())
    assert t["state_reclaimed"] == obl.alloc_of(160) + obl.alloc_of(320) and t["K_reclaimed"] == 0
    assert t["before_close"] == out["rounds"][0]["total"]["alloc"]
    assert t["after_close"] == t["before_close"] - t["attempts_reclaimed"] - t["state_reclaimed"]
    assert sim["open_rounds_alloc"] == out["rounds"][1]["total"]["alloc"]
    assert out["reclaim_measured"] is None                      # no tombstone in this directory
    # the alloc figure is the model applied per file (never below apparent)
    assert out["total"]["alloc"] >= out["total"]["apparent"]


def test_a_disagreeing_bytes_block_is_reported_not_hidden(tmp_path):
    run = tmp_path / "run"
    r0 = run / "round000_r0"
    _attempt(r0 / "R" / "shard0.a0", {"records.bin": 100, "refs.bin": 16})
    (r0 / "CLOSED.json").write_bytes(sh.json_dumps_canonical(
        {"kind": "CLOSED", "barrier": "round000_r0", "segments": [],
         "bytes": {"attempts": {"R": 999}, "drivers": 0, "state": 0, "segments": 0, "total": 999}}).encode())
    out = obl.Ledger(run).build()
    chk = out["closed_bytes_blocks"]["round000_r0"]
    assert chk["equal"] is False and chk["ledger"]["attempts"] == {"R": 116} and chk["closed"]["attempts"] == {"R": 999}


def test_the_f4_state_snapshot_allocates_its_manifest_and_nothing_else(tmp_path):
    """barrier_floor F-4 (N-2): `round<i>/state/` holds a manifest of BINDINGS to the
    K slices. Its `known` / `opened` blocks declare the bytes of files the `K` group
    already counts, so the ledger must NOT add them -- the state group goes to 0 and
    the run's total does not count one key twice."""
    st = tmp_path / "round000_r0" / "state"
    st.mkdir(parents=True)
    owners = [{"dir": f"/x/K/shard{o}.a0", "manifest_sha": chr(97 + o) * 64,
               "registered.keys": {"sha256": "1" * 64, "bytes": 16_000_000, "count": 1_000_000},
               "dropped.keys": {"sha256": "3" * 64, "bytes": 16_000_000, "count": 1_000_000},
               "opened.keys": {"sha256": "2" * 64, "bytes": 32_000_000, "count": 2_000_000}}
              for o in range(2)]
    raw = sh.json_dumps_canonical(sh.StateBindings(owners, 2).manifest()).encode()
    (st / "manifest.json").write_bytes(raw)
    led = obl.Ledger(tmp_path)
    got = led.state(st)
    assert got["files_apparent"] == 0                 # the 128 MB of keys are the K slices'
    assert got["files"]["manifest.json"]["apparent"] == len(raw)
    # the pre-F-4 form still accounts the two key files it declares
    st2 = tmp_path / "round001_s1" / "state"
    st2.mkdir(parents=True)
    (st2 / "manifest.json").write_bytes(sh.json_dumps_canonical(
        {"format_version": 3, "known.keys": {"sha256": "1" * 64, "bytes": 160, "n_known": 10},
         "opened.keys": {"sha256": "2" * 64, "bytes": 320, "n_opened": 20}}).encode())
    assert obl.Ledger(tmp_path).state(st2)["files_apparent"] == 480
