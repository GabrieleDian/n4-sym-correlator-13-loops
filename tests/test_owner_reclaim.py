"""reclaim_transaction RC-2 / RC-3: `scripts/owner_reclaim.py` on a synthetic
owner-resident run directory -- the transaction (targets by the rules, the
tombstone, the deletions through descriptors), the chain scan and every
refusal of the allowlist and of the recovery path, none of them an assert.
The real-data legs (four shas with and without --reclaim, kill-and-resume)
are the login-node gates recorded in `scientific_log/reclaim_transaction/`.
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import owner_reclaim as RC  # noqa: E402
import sharded as sh  # noqa: E402

N = 2


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _attempt(d, roles):
    """An executor-schema attempt with the given {role: bytes}; -> bind entry."""
    d.mkdir(parents=True, exist_ok=True)
    per = {}
    for name, n in roles.items():
        data = bytes([n % 251]) * n
        (d / name).write_bytes(data)
        per[name] = {"bytes": n, "count": max(0, n // 16), "sha256": sh.sha256_bytes(data)}
    m = {"format_version": 3, "task_sha": "t" * 64, "attempt": {"attempt": 0, "engine": "pure", "loop": 7},
         "projection": {"counters": {"records": 1}, "kpath_counts": {}, "roles": per}}
    mb = sh.json_dumps_canonical(m).encode()
    (d / "manifest.json").write_bytes(mb)
    (d.parent / f"issued_{d.name}.json").write_bytes(b"{}")
    return {"dir": str(d), "manifest_sha": sh.sha256_bytes(mb)}


def _state(rdir, kdirs=None):
    """The F-4 state snapshot: ONE manifest of bindings to the round's K slices
    and no key files at all, so nothing here is ever a reclaim target."""
    st = rdir / "state"
    st.mkdir(parents=True, exist_ok=True)
    owners = []
    for o in range(2):
        e = {"dir": (kdirs[o] if kdirs else f"{rdir}/K/shard{o}.a0"), "manifest_sha": chr(97 + o) * 64}
        for role in sh.StateBindings.ROLES:
            e[role] = {"sha256": sh.sha256_bytes(f"{o}{role}".encode()), "bytes": 16 * (o + 1), "count": o + 1}
        owners.append(e)
    # the REAL manifest the coordinator writes, not a hand-shaped lookalike (round 4)
    mb = sh.json_dumps_canonical(sh.StateBindings(owners, 2).manifest()).encode()
    (st / "manifest.json").write_bytes(mb)
    return {"dir": str(st), "manifest_sha": sh.sha256_bytes(mb), "bytes": 0}


class Run:
    """A synthetic run directory with `n` closed barriers r0, s1, s2, ... each with
    pull/B, R, C1, tail, K attempts, a state snapshot and one segment."""

    def __init__(self, root, n_closed):
        self.root = root
        root.mkdir()
        (root / "run.json").write_bytes(sh.json_dumps_canonical({"loop": 7, "N": N}).encode())
        (root / "genesis" / "K").mkdir(parents=True)
        self.names = []
        prev_sha = None
        for i in range(n_closed):
            tag = "r0" if i == 0 else f"s{i}"
            name = f"round{i:03d}_{tag}"
            self.names.append(name)
            rd = root / name
            att = {}
            prod = "pull" if i == 0 else "B"
            att[prod] = [_attempt(rd / prod / f"shard{j}.a0", ({f"to{o}.records": 100 + o for o in range(N)} if i == 0 else {"records.bin": 300})
                                  | {f"to{o}.inserts": 32 for o in range(N)}) for j in range(N)]
            if i > 0:
                att["A"] = [_attempt(rd / "A" / f"shard{j}.a0", {f"to{o}.triples": 64 for o in range(N)}) for j in range(N)]
                (rd / "A" / "drivers_shard0.bin").write_bytes(b"d" * 48)
            att["R"] = [_attempt(rd / "R" / f"shard{j}.a0", {"records.bin": 200, "g0.reg": 28, "g0.heap": 0, "g0.dropped": 16,
                                                              "g0.drivers": 0, "refs.bin": 32}) for j in range(N)]
            att["C"] = {"1": [_attempt(rd / "C1" / f"shard{j}.a0", {"values.tab": 40, "proposals.bin": 0, "consumed.keys": 16,
                                                                     "next_blocked.bin": 0, "refd.keys": 16, "normalized.records": 80})
                              for j in range(N)]}
            att["tail"] = _attempt(rd / "tail" / "shard0.a0", {"values.tab": 8, "parked.keys": 0} | {f"owner{o}.keys": 16 for o in range(N)})
            att["K"] = [_attempt(rd / "K" / f"shard{j}.a0", {"registry.tab": 56, "registry.heap": 0, "registered.keys": 32,
                                                              "dropped.keys": 16, "opened.keys": 64, "blocked.bin": 0,
                                                              "nz.run": 24, "unknown.run": 0, "new_nz.run": 24}) for j in range(N)]
            seg = root / "segments" / name / "C1" / "owner0.stream"
            _write(seg, b"s" * 500)
            rec = {"kind": "CLOSED", "closed_version": RC.CLOSED_VERSION, "barrier": name, "tag": tag, "round": 0, "index": i,
                   "prev_closed_sha": prev_sha, "attempts": att, "state": _state(rd),
                   "drivers_files": ([{"name": "drivers_shard0.bin", "sha": sh.sha256_bytes(b"d" * 48), "bytes": 48, "count": 2}] if i else []),
                   "segments": [{"barrier": name, "step": "C1", "owner": 0, "path": f"segments/{name}/C1/owner0.stream",
                                 "sha": sh.sha256_bytes(b"s" * 500), "bytes": 500, "count": 5}],
                   "counters": {"records": 1}, "bytes": {}, "reclaimed": []}
            data = sh.json_dumps_canonical(rec).encode()
            (rd / "CLOSED.json").write_bytes(data)
            prev_sha = sh.sha256_bytes(data)
        self.dfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)

    def chain(self):
        return RC.Chain(self.dfd, N).scan()

    def closed_bytes(self, name):
        return (self.root / name / "CLOSED.json").read_bytes()

    def rewrite_closed(self, name, mutate):
        """Rewrite one CLOSED.json (and re-chain the later ones) for the refusal tests."""
        rec = json.loads(self.closed_bytes(name))
        mutate(rec)
        prev = None
        for n_ in self.names:
            r_ = rec if n_ == name else json.loads(self.closed_bytes(n_))
            r_["prev_closed_sha"] = prev
            data = sh.json_dumps_canonical(r_).encode()
            (self.root / n_ / "CLOSED.json").write_bytes(data)
            prev = sh.sha256_bytes(data)

    def bind_in_next(self, b, entry):
        nxt = self.names[self.names.index(b) + 1]
        self.rewrite_closed(nxt, lambda r: r.__setitem__("reclaimed", r.get("reclaimed", []) + [entry]))


def _files(d):
    return sorted(p.name for p in Path(d).iterdir())


def _snapshot(root):
    """Every path under `root` with the sha256 of its CONTENT (directories and
    symlinks by kind): the byte-identical-after-a-refusal check."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_symlink():
            out[str(p)] = ("link", os.readlink(p))
        elif p.is_dir():
            out[str(p)] = ("dir",)
        else:
            out[str(p)] = ("file", sh.sha256_bytes(p.read_bytes()))
    return out


# ------------------------------------------------------------- the transaction

def test_the_close_reclaims_attempts_state_and_the_slice_two_back_and_nothing_else(tmp_path):
    run = Run(tmp_path / "run", 3)
    chain = run.chain()
    r0, s1, s2 = run.names
    before = {n: _files(run.root / n / "K" / "shard0.a0") for n in run.names}
    entry = RC.reclaim_after_close(chain, s2, log=lambda m: None)
    tomb = json.loads((run.root / s2 / "RECLAIMED.json").read_bytes())
    assert entry["sha"] == sh.sha256_bytes((run.root / s2 / "RECLAIMED.json").read_bytes())
    kinds = {t["kind"] for t in tomb["targets"]}
    assert kinds == {"attempt", "slice"}        # F-4: the state snapshot has no file to reclaim
    # s2's attempt role files are gone, the manifests and markers stay
    for step in ("A", "B", "R", "C1"):
        assert _files(run.root / s2 / step / "shard0.a0") == ["manifest.json"], step
        assert "issued_shard0.a0.json" in _files(run.root / s2 / step)
    assert _files(run.root / s2 / "tail" / "shard0.a0") == ["manifest.json"]
    assert _files(run.root / s2 / "state") == ["manifest.json"]
    # the drivers file, s2's own K, s1's K and every segment stay; r0's K is gone
    assert (run.root / s2 / "A" / "drivers_shard0.bin").exists()
    assert _files(run.root / s2 / "K" / "shard0.a0") == before[s2]
    assert _files(run.root / s1 / "K" / "shard0.a0") == before[s1]
    assert _files(run.root / r0 / "K" / "shard0.a0") == ["manifest.json"]
    assert (run.root / "segments" / s2 / "C1" / "owner0.stream").read_bytes() == b"s" * 500
    # r0's and s1's attempts were NOT touched (only the close of s2 ran)
    assert "records.bin" in _files(run.root / s1 / "B" / "shard0.a0")
    assert tomb["bytes"] == sum(t["bytes"] for t in tomb["targets"]) and tomb["n_targets"] == len(tomb["targets"])
    assert chain.pending == [entry]
    # a second transaction for the same close is refused (the tombstone exists)
    with pytest.raises(sh.ShardRefusal, match="already exists"):
        RC.reclaim_after_close(chain, s2, log=lambda m: None)


def test_a_target_already_absent_at_the_close_is_a_refusal_before_the_tombstone(tmp_path):
    run = Run(tmp_path / "run", 2)
    chain = run.chain()
    (run.root / run.names[1] / "R" / "shard1.a0" / "refs.bin").unlink()
    with pytest.raises(sh.ShardRefusal, match="already absent .* deleted outside a tombstone"):
        RC.reclaim_after_close(chain, run.names[1], log=lambda m: None)
    assert not (run.root / run.names[1] / "RECLAIMED.json").exists()
    assert (run.root / run.names[1] / "R" / "shard0.a0" / "refs.bin").exists()      # nothing deleted


def test_a_retroactive_reclaim_of_an_earlier_close_claims_its_own_targets_only(tmp_path):
    """A resume that turns --reclaim on after barriers closed without it runs
    the transaction for each of them in chain order; each claims its own
    attempts and the slice two before IT, never a later one."""
    run = Run(tmp_path / "run", 4)
    r0, s1, s2, s3 = run.names
    chain = run.chain()
    e1 = RC.reclaim_after_close(chain, s1, log=lambda m: None)          # s1 first: no slice yet (index 1)
    t1 = json.loads((run.root / s1 / "RECLAIMED.json").read_bytes())
    assert {t["kind"] for t in t1["targets"]} == {"attempt"}
    e2 = RC.reclaim_after_close(chain, s2, log=lambda m: None)          # s2: claims K(r0)
    t2 = json.loads((run.root / s2 / "RECLAIMED.json").read_bytes())
    assert {(t["kind"], t["barrier"]) for t in t2["targets"] if t["kind"] == "slice"} == {("slice", r0)}
    assert _files(run.root / r0 / "K" / "shard0.a0") == ["manifest.json"]
    assert "nz.run" in _files(run.root / s1 / "K" / "shard0.a0") and "nz.run" in _files(run.root / s3 / "K" / "shard0.a0")
    assert "records.bin" in _files(run.root / s3 / "B" / "shard0.a0")            # s3 untouched
    assert chain.pending == [e1, e2]
    with pytest.raises(sh.ShardRefusal, match="not a closed barrier"):
        RC.reclaim_after_close(chain, "round009_s9", log=lambda m: None)


# ------------------------------------------------------------- the chain and the resume path

def _reclaim_and_rescan(run, b):
    chain = run.chain()
    entry = RC.reclaim_after_close(chain, b, log=lambda m: None)
    return entry


def test_an_unbound_tombstone_is_pending_and_a_bound_one_is_not(tmp_path):
    run = Run(tmp_path / "run", 3)
    entry = _reclaim_and_rescan(run, run.names[2])
    chain = run.chain()
    assert chain.pending == [entry] and chain.tombstones[run.names[2]]["bound_by"] is None
    # bind it in a later CLOSED.json (here: rewrite s2's own successor is absent, so bind in the certificate)
    (run.root / "CERTIFIED.json").write_bytes(sh.json_dumps_canonical({"kind": "CERTIFIED", "reclaimed": [entry]}).encode())
    chain = run.chain()
    assert chain.pending == [] and chain.tombstones[run.names[2]]["bound_by"] == "CERTIFIED.json"
    assert (run.names[2], "B", "shard0.a0", "records.bin") in chain.named


def test_a_bound_tombstone_that_is_missing_or_altered_is_refused(tmp_path):
    run = Run(tmp_path / "run", 3)
    entry = _reclaim_and_rescan(run, run.names[1])
    run.bind_in_next(run.names[1], entry)
    run.chain()                                               # consistent: fine
    tp = run.root / run.names[1] / "RECLAIMED.json"
    raw = tp.read_bytes()
    tp.write_bytes(raw.replace(b'"n_targets"', b'"n_targetz"'))
    with pytest.raises(sh.ShardRefusal, match="hashes to"):
        run.chain()
    tp.unlink()
    with pytest.raises(sh.ShardRefusal, match="does not exist"):
        run.chain()


def test_a_tombstone_of_an_unclosed_round_and_a_broken_chain_are_refused(tmp_path):
    run = Run(tmp_path / "run", 3)
    open_round = run.root / "round003_s3"
    open_round.mkdir()
    (open_round / "RECLAIMED.json").write_bytes(b"{}")
    with pytest.raises(sh.ShardRefusal, match="unclosed barrier"):
        run.chain()
    (open_round / "RECLAIMED.json").unlink()
    run.chain()
    (run.root / run.names[1] / "CLOSED.json").unlink()
    with pytest.raises(sh.ShardRefusal, match="not a prefix"):
        run.chain()


def test_a_version_1_closed_record_is_refused_legibly(tmp_path):
    run = Run(tmp_path / "run", 2)
    run.rewrite_closed(run.names[0], lambda r: r.pop("closed_version"))
    with pytest.raises(sh.ShardRefusal, match="closed_version"):
        run.chain()


@pytest.mark.parametrize("mutate, why", [
    (lambda t, run: t.update(step="segments", file="owner0.stream"), "not a reclaimable step"),
    (lambda t, run: t.update(file="CLOSED.json"), "not a role file"),
    (lambda t, run: t.update(file="manifest.json"), "not a role file"),
    (lambda t, run: t.update(file="../../segments/x"), "not a plain name"),
    (lambda t, run: t.update(attempt="../K"), "not a plain name"),
    (lambda t, run: t.update(attempt="shardX"), "not an attempt directory name"),
    (lambda t, run: t.update(barrier="/etc"), "not a plain name"),
    (lambda t, run: t.update(barrier="round000_r0", bound_by={"barrier": "round000_r0", "sha": json.loads(run.closed_bytes("round001_s1"))["prev_closed_sha"]}),
     "not a reclaimable step of barrier"),
    (lambda t, run: t.update(kind="slice", step="K", barrier="round001_s1", file="nz.run",
                             bound_by={"barrier": "round001_s1", "sha": json.loads(run.closed_bytes("round002_s2"))["prev_closed_sha"]}),
     "not the K slice two closes before"),
    (lambda t, run: t.update(kind="state", step="state", attempt=None, file="manifest.json"), "NEVER reclaimed"),
    (lambda t, run: t.update(bound_by={"barrier": "round002_s2", "sha": "0" * 64}), "not bound by"),
    (lambda t, run: t.update(kind="whatever"), "target kind"),
    # review round 1, finding 3: the allowlist is tied to what CLOSED.json ACCEPTED
    (lambda t, run: t.update(attempt="shard9.a0"), "not an attempt .* accepted"),
    (lambda t, run: t.update(attempt="shard0.a1"), "not an attempt .* accepted"),
    (lambda t, run: t.update(manifest_sha="0" * 64), "named under manifest"),
    # F-4: a state target of ANY shape is a tombstone from an earlier build
    (lambda t, run: t.update(kind="state", step="state", attempt=None, file="known.keys", manifest_sha="1" * 64),
     "NEVER reclaimed"),
])
def test_a_forged_tombstone_target_is_refused_before_any_deletion(tmp_path, mutate, why):
    run = Run(tmp_path / "run", 3)
    b = run.names[2]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    t = dict(next(t_ for t_ in targets if t_["kind"] == "attempt" and t_["step"] == "B"))   # (the list sorts r0's slice first)
    t["bound_by"] = dict(t["bound_by"])
    mutate(t, run)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": 1, "bytes": t["bytes"], "targets": [t]}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    snapshot = _snapshot(run.root)
    with pytest.raises(sh.ShardRefusal, match=why):
        run.chain()
    assert _snapshot(run.root) == snapshot, "the refusal mutated the directory"


def test_a_symlinked_attempt_directory_is_refused_before_any_deletion(tmp_path):
    run = Run(tmp_path / "run", 3)
    b = run.names[2]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": len(targets), "bytes": sum(t["bytes"] for t in targets), "targets": targets}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    # swap an attempt directory for a symlink to the segments (an outside-the-allowlist target)
    victim = run.root / b / "R" / "shard0.a0"
    import shutil
    shutil.rmtree(victim)
    victim.symlink_to(run.root / "segments" / b / "C1")
    # since round 2 the scan reads every target's manifest through descriptors, so the
    # symlink is met (and refused) by the scan itself -- before any completion could run
    with pytest.raises(sh.ShardRefusal, match="cannot hold .* as a directory"):
        run.chain()
    assert (run.root / "segments" / b / "C1" / "owner0.stream").exists()
    assert (run.root / b / "B" / "shard0.a0" / "records.bin").exists()          # nothing of the list went


def test_completion_is_idempotent_and_the_resume_check_accepts_tombstoned_files_only(tmp_path):
    run = Run(tmp_path / "run", 3)
    b = run.names[2]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": len(targets), "bytes": sum(t["bytes"] for t in targets), "targets": targets}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    # a "kill mid-delete": half the targets already gone
    for t in targets[: len(targets) // 2]:
        p = run.root / t["barrier"] / t["step"] / (t["attempt"] or "") / t["file"]
        p.unlink()
    chain = run.chain()
    rec = chain.by_name[b]
    # the resume check: present files verified, absent ones tombstoned
    present, tomb = RC.check_attempt(chain, b, "B", rec["attempts"]["B"][0], "test")
    assert present + tomb == 1 + N
    assert RC.check_state(chain, b, rec["state"], "test") == (0, 0)     # F-4: the manifest alone
    n1 = RC.complete_tombstone(chain, b, log=lambda m: None)
    n2 = RC.complete_tombstone(chain, b, log=lambda m: None)
    assert n1 > 0 and n2 == 0
    for t in targets:
        assert not (run.root / t["barrier"] / t["step"] / (t["attempt"] or "") / t["file"]).exists()
    # after completion every absent file is still accounted for
    assert RC.check_attempt(chain, b, "R", rec["attempts"]["R"][1], "test") == (0, 6)
    # an absent file NOBODY tombstoned is a refusal naming the path
    (run.root / run.names[1] / "R" / "shard0.a0" / "refs.bin").unlink()
    with pytest.raises(sh.ShardRefusal, match=r"round001_s1/R/shard0.a0/refs.bin is absent and no tombstone"):
        RC.check_attempt(chain, run.names[1], "R", chain.by_name[run.names[1]]["attempts"]["R"][0], "test")
    # and a manifest that no longer hashes to its binding
    mp = run.root / run.names[1] / "R" / "shard1.a0" / "manifest.json"
    mp.write_bytes(mp.read_bytes() + b"\n")
    with pytest.raises(sh.ShardRefusal, match="manifest.json hashes to"):
        RC.check_attempt(chain, run.names[1], "R", chain.by_name[run.names[1]]["attempts"]["R"][1], "test")


def test_refusals_are_not_asserts():
    src = (ROOT / "scripts" / "owner_reclaim.py").read_text()
    assert "\n    assert " not in src and "\nassert " not in src


def test_an_unaccepted_attempt_named_by_an_unbound_tombstone_is_refused_before_deletion(tmp_path):
    """review round 1, finding 3: a syntactically valid attempt directory CLOSED.json
    never accepted (a redundant or orphaned one) is not a target, even when its
    files exist and the tombstone is unbound."""
    run = Run(tmp_path / "run", 3)
    b = run.names[2]
    extra = _attempt(run.root / b / "R" / "shard9.a0", {"records.bin": 200, "g0.reg": 28, "g0.heap": 0, "g0.dropped": 16,
                                                         "g0.drivers": 0, "refs.bin": 32})
    chain = run.chain()
    targets = [t for t in RC.compute_targets(chain, b) if t["kind"] == "attempt" and t["step"] == "R"]
    forged = dict(targets[0], attempt="shard9.a0", manifest_sha=extra["manifest_sha"])
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": 1, "bytes": forged["bytes"], "targets": [forged]}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    snap = _snapshot(run.root)
    with pytest.raises(sh.ShardRefusal, match="not an attempt .* accepted"):
        run.chain()
    assert _snapshot(run.root) == snap


def test_the_state_snapshot_has_no_reclaimable_file_and_its_manifest_is_still_bound(tmp_path):
    """barrier_floor F-4 (N-2), replacing the pre-F-4 test of this name: the state
    is ONE manifest of bindings, so a close proposes no state target, a tombstone
    that names one was written by an earlier build, and what `check_state` still
    does -- tie the directory's manifest to the sha CLOSED.json bound -- is
    unchanged."""
    run = Run(tmp_path / "run", 2)
    b = run.names[1]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    assert not [t for t in targets if t["kind"] == "state"]
    assert RC.check_state(chain, b, chain.by_name[b]["state"], "t") == (0, 0)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": len(targets), "bytes": sum(t["bytes"] for t in targets), "targets": targets}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    chain = run.chain()
    # a tombstone of an earlier build, naming a state file that no longer exists
    forged = dict(next(t for t in targets if t["kind"] == "attempt"),
                  kind="state", step="state", attempt=None, file="known.keys")
    (run.root / b / "RECLAIMED.json").unlink()
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(
        dict(trec, n_targets=1, bytes=forged["bytes"], targets=[forged])).encode())
    with pytest.raises(sh.ShardRefusal, match="NEVER reclaimed"):
        run.chain()
    (run.root / b / "RECLAIMED.json").unlink()
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    chain = run.chain()
    # the surviving binding: the state manifest on disk must hash to what CLOSED.json
    # accepted -- replacing it (even with a self-consistent one) is a refusal
    sm = run.root / b / "state" / "manifest.json"
    fv = f'"format_version":{sh.FORMAT_VERSION}'.encode()       # the literal follows the bump (l13_memory M-5)
    assert fv in sm.read_bytes()
    sm.write_bytes(sm.read_bytes().replace(fv, fv + b',"x":1'))
    with pytest.raises(sh.ShardRefusal, match="CLOSED.json bound"):
        RC.check_state(chain, b, chain.by_name[b]["state"], "t")


def test_a_core_certificate_binds_too(tmp_path):
    """review round 1, finding 8: CORE_CERTIFIED.json is a binder like CERTIFIED.json."""
    run = Run(tmp_path / "run", 2)
    chain = run.chain()
    entry = RC.reclaim_after_close(chain, run.names[1], log=lambda m: None)
    (run.root / "CORE_CERTIFIED.json").write_bytes(sh.json_dumps_canonical({"kind": "CORE_CERTIFIED", "reclaimed": [entry]}).encode())
    chain = run.chain()
    assert chain.pending == [] and chain.tombstones[run.names[1]]["bound_by"] == "CORE_CERTIFIED.json"
    (run.root / "CERTIFIED.json").write_bytes(b"{}")
    with pytest.raises(sh.ShardRefusal, match="both CERTIFIED.json and CORE_CERTIFIED.json"):
        run.chain()


def test_a_zero_work_close_is_a_chain_member_without_a_slice(tmp_path):
    """review round 1, finding 4: the zero-work determination round leaves a terminal
    CLOSED record (attempts A only, no K); the chain accepts it, its own close
    reclaims its survey files and its state and the slice two back, and the
    slice it does not have is simply not a target of the close after it."""
    run = Run(tmp_path / "run", 3)
    r0, s1, s2 = run.names
    zw = run.root / "round003_det"
    a = [_attempt(zw / "A" / f"shard{j}.a0", {f"to{o}.triples": 0 for o in range(N)}) for j in range(N)]
    (zw / "A" / "drivers_shard0.bin").write_bytes(b"d" * 48)
    rec = {"kind": "CLOSED", "closed_version": RC.CLOSED_VERSION, "barrier": "round003_det", "tag": "det", "round": 1, "index": 3, "zero_work": True,
           "prev_closed_sha": sh.sha256_bytes(run.closed_bytes(s2)), "attempts": {"A": a}, "state": _state(zw),
           "drivers_files": [{"name": "drivers_shard0.bin", "sha": sh.sha256_bytes(b"d" * 48), "bytes": 48, "count": 2}],
           "segments": [], "counters": {"records": 0}, "bytes": {}, "reclaimed": []}
    (zw / "CLOSED.json").write_bytes(sh.json_dumps_canonical(rec).encode())
    chain = run.chain()
    assert [c["name"] for c in chain.closed] == [r0, s1, s2, "round003_det"]
    targets = RC.compute_targets(chain, "round003_det")
    assert {(t["kind"], t["barrier"]) for t in targets} == {("attempt", "round003_det"), ("slice", s1)}
    RC.reclaim_after_close(chain, "round003_det", log=lambda m: None)
    assert _files(zw / "A" / "shard0.a0") == ["manifest.json"] and (zw / "A" / "drivers_shard0.bin").exists()
    assert "nz.run" in _files(run.root / s2 / "K" / "shard0.a0") and _files(run.root / s1 / "K" / "shard0.a0") == ["manifest.json"]


# ------------------------------------------------------------- review round 2

@pytest.mark.parametrize("mutate, why", [
    (lambda r: r.__setitem__("attempts", [1]), "`attempts` is not a record"),
    (lambda r: r["attempts"].__setitem__("R", [{"dir": 3, "manifest_sha": "x"}]), "`attempts.R`"),
    (lambda r: r.__setitem__("state", ["x"]), "`state`"),
    (lambda r: r["segments"][0].__setitem__("path", "/etc/passwd"), "segment path"),
    (lambda r: r["segments"][0].__setitem__("path", "segments/round001_s1/C1/../../../x"), "segment path"),
    (lambda r: r["segments"][0].__setitem__("path", "segments/round000_r0/C1/owner0.stream"), "segment path"),
    (lambda r: r["drivers_files"].__setitem__(0, {"name": "../CLOSED.json", "sha": "0" * 64, "bytes": 1, "count": 0}), "drivers_files"),
    (lambda r: r.__setitem__("reclaimed", {"a": 1}), "`reclaimed` is not a list"),
    (lambda r: r.__setitem__("reclaimed", [{"barrier": 1}]), "malformed"),
    (lambda r: r.__setitem__("tag", 7), "`tag` is not a string"),
    (lambda r: r.__setitem__("counters", [1]), "`counters` is not a record"),
])
def test_a_malformed_closed_record_is_a_refusal_naming_the_barrier(tmp_path, mutate, why):
    """review round 2, findings 3 and 5: every field a resume reads has the shape the
    coordinator writes -- an absolute or escaping segment path, a drivers name that
    is not drivers_shard<i>.bin, a list where a record is expected -- and a
    deviation is a ShardRefusal, never a raw exception."""
    run = Run(tmp_path / "run", 2)
    run.rewrite_closed(run.names[1], mutate)
    with pytest.raises(sh.ShardRefusal, match=why):
        run.chain()


@pytest.mark.parametrize("mutate, why", [
    (lambda t: t.update(bytes=-999), "lacks its bytes"),
    (lambda t: t.pop("sha256"), "lacks its bytes"),
    (lambda t: t.update(bytes=t["bytes"] + 1), "not what its manifest declares"),
    (lambda t: t.update(sha256="f" * 64), "not what its manifest declares"),
    (lambda t: t.update(file="g0.heap", bytes=5, sha256=sh.sha256_bytes(b"\x05" * 5)), "not what its manifest declares"),
    (lambda t: t.update(bound_by=[1]), "no `bound_by` record"),
])
def test_a_target_must_carry_what_the_bound_manifest_declares(tmp_path, mutate, why):
    """review round 2, finding 4: (file, bytes, sha256) of every target equal the bound
    manifest's entry; a declared-elsewhere role, a wrong size, a wrong sha or a
    missing field is refused by the scan, before any deletion."""
    run = Run(tmp_path / "run", 3)
    b = run.names[2]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    t = dict(next(t_ for t_ in targets if t_["kind"] == "attempt" and t_["step"] == "R" and t_["file"] == "records.bin"))
    mutate(t)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": 1, "bytes": t.get("bytes", 0), "targets": [t]}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    snap = _snapshot(run.root)
    with pytest.raises(sh.ShardRefusal, match=why):
        run.chain()
    assert _snapshot(run.root) == snap


def test_a_failed_record_binds_and_two_terminal_records_are_refused(tmp_path):
    """review round 2, finding 1: FAILED.json is a terminal record like the two
    certificates -- it binds, and it is the last binder."""
    run = Run(tmp_path / "run", 2)
    chain = run.chain()
    entry = RC.reclaim_after_close(chain, run.names[1], log=lambda m: None)
    (run.root / "FAILED.json").write_bytes(sh.json_dumps_canonical({"kind": "FAILED", "reclaimed": [entry]}).encode())
    chain = run.chain()
    assert chain.pending == [] and chain.tombstones[run.names[1]]["bound_by"] == "FAILED.json"
    (run.root / "CORE_CERTIFIED.json").write_bytes(b"{}")
    with pytest.raises(sh.ShardRefusal, match="both .* exist"):
        run.chain()


# ------------------------------------------------------------- review round 3

@pytest.mark.parametrize("which", ["round001_s1/CLOSED.json", "round001_s1/RECLAIMED.json", "CERTIFIED.json"])
def test_a_top_level_record_that_is_not_an_object_is_a_refusal(tmp_path, which):
    """review round 3, finding 2: a CLOSED record, a tombstone or a terminal record
    that is JSON but not an object is refused by name, never dereferenced."""
    run = Run(tmp_path / "run", 2)
    chain = run.chain()
    RC.reclaim_after_close(chain, run.names[1], log=lambda m: None)
    (run.root / which).write_bytes(b"[]\n")
    with pytest.raises(sh.ShardRefusal, match="not a JSON object"):
        run.chain()


def test_a_malformed_bound_manifest_behind_a_target_is_a_refusal(tmp_path):
    """review round 3, finding 2: a state manifest that is a list, a role entry with
    non-numeric bytes -- refusals naming the manifest, before any deletion."""
    run = Run(tmp_path / "run", 2)
    b = run.names[1]
    chain = run.chain()
    targets = RC.compute_targets(chain, b)
    trec = {"kind": "RECLAIMED", "reclaim_version": 1, "barrier": b, "closed_sha": chain.by_name[b]["sha"],
            "n_targets": len(targets), "bytes": sum(t["bytes"] for t in targets), "targets": targets}
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    # (a) a role entry with non-numeric bytes in the bound R manifest, re-bound in CLOSED.json
    mp = run.root / b / "R" / "shard0.a0" / "manifest.json"
    m = json.loads(mp.read_bytes())
    m["projection"]["roles"]["records.bin"]["bytes"] = "two hundred"
    mb = sh.json_dumps_canonical(m).encode()
    mp.write_bytes(mb)
    run.rewrite_closed(b, lambda r: r["attempts"]["R"][0].__setitem__("manifest_sha", sh.sha256_bytes(mb)))
    new_closed_sha = sh.sha256_bytes(run.closed_bytes(b))
    for t in targets:
        if t["step"] == "R" and t["attempt"] == "shard0.a0":
            t["manifest_sha"] = sh.sha256_bytes(mb)
        if t["barrier"] == b:
            t["bound_by"]["sha"] = new_closed_sha       # the record was rewritten: re-bind the forged targets
    trec["closed_sha"] = new_closed_sha
    (run.root / b / "RECLAIMED.json").write_bytes(sh.json_dumps_canonical(trec).encode())
    snap = _snapshot(run.root)
    with pytest.raises(sh.ShardRefusal, match="manifest.json is malformed"):
        run.chain()
    assert _snapshot(run.root) == snap


def test_a_fresh_chain_has_no_terminal_record_name():
    """Round 3, the certificate_name regression: a fresh run's chain (never scanned)
    must expose the terminal record's name as None, not raise at certify."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
        try:
            c = RC.Chain(fd, N)
            assert c.certificate_name is None and c.certified is None and c.pending == []
        finally:
            os.close(fd)


def test_a_tombstone_without_its_bytes_is_refused_by_the_scan(tmp_path):
    """review round 4, finding 3: `bytes` is read by binding_entry after validation."""
    run = Run(tmp_path / "run", 2)
    b = run.names[1]
    chain = run.chain()
    RC.reclaim_after_close(chain, b, log=lambda m: None)
    tp = run.root / b / "RECLAIMED.json"
    t = json.loads(tp.read_bytes()); del t["bytes"]
    tp.write_bytes(sh.json_dumps_canonical(t).encode())
    with pytest.raises(sh.ShardRefusal, match="`bytes` is not an integer"):
        run.chain()


def test_a_stale_temp_of_a_reused_pid_is_a_named_refusal(tmp_path, monkeypatch):
    """review round 5, finding 4: a `.tmp-<host>-<pid>` a killed run left behind, met by a
    run with the same pid, is a refusal naming the file, never a raw FileExistsError."""
    run = Run(tmp_path / "run", 2)
    b = run.names[1]
    chain = run.chain()
    (run.root / b / f"RECLAIMED.json.tmp-{os.uname().nodename}-{os.getpid()}").write_bytes(b"x")
    with pytest.raises(sh.ShardRefusal, match="already exists .* pid reused"):
        RC.reclaim_after_close(chain, b, log=lambda m: None)
    d = tmp_path / "pub"
    d.mkdir()
    (d / f"a.json.tmp-{os.uname().nodename}-{os.getpid()}").write_bytes(b"x")
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(sh.ShardRefusal, match="already exists .* pid reused"):
            sh.publish_bytes(fd, "a.json", b"{}")
    finally:
        os.close(fd)


def test_a_tombstones_aggregate_must_be_the_sum_of_its_targets(tmp_path):
    """review round 5 (LOW 4): `bytes` used to be type-checked only, so a tombstone
    could carry any total and the next CLOSED record -- or the certificate -- would
    copy that number into the run's durable byte accounting."""
    run = Run(tmp_path / "run", 2)
    b = run.names[1]
    RC.reclaim_after_close(run.chain(), b, log=lambda m: None)
    tp = run.root / b / "RECLAIMED.json"
    t = json.loads(tp.read_bytes())
    assert t["bytes"] == sum(x["bytes"] for x in t["targets"]) > 0
    tp.write_bytes(sh.json_dumps_canonical(dict(t, bytes=t["bytes"] + 1)).encode())
    with pytest.raises(sh.ShardRefusal, match="targets sum to"):
        run.chain()
    # and the rule it records describes the transaction that happened (round 5, LOW 2)
    tp.write_bytes(sh.json_dumps_canonical(t).encode())
    assert "state: NOTHING" in t["rules"] and "known.keys" not in t["rules"]
    assert not [x for x in t["targets"] if x["kind"] == "state"]
