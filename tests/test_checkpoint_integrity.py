"""Checkpoint v10/v11 integrity: the body trailer and the record-stream
prefix digest (M-P4a, `scientific_log/post_s_closure/`).

Both digests are UNKEYED and stored beside the data, so what they buy is
corruption/truncation detection, not authentication: anyone who can
rewrite the checkpoint can recompute the trailer (review round 1,
finding 5). The code says "integrity check" for that reason.

review round 7 enumerated every result-shaping input of a `P(L)` run
against the checkpoint identity, found the identity complete, and named
three PRE-EXISTING holes in what a resume TRUSTS without verification:

  6. the record-stream prefix had no checksum, so a SAME-LENGTH mutation
     of a retained record silently altered `content_sha` and the uniform
     residual audit;
  7. the checkpoint body was not integrity-checked -- structural checks on
     the flat tables, nothing on `graphs`/`status`/`val`/`blocked`/
     `watch`;
  8. the engine and loop refusals were `assert`s, so they vanished under
     `python -O` while the SystemExit checks beside them stayed.

They were routed to this milestone because M-P4a is the next time the
checkpoint contract is opened. These tests cover the primitives; the
end-to-end refusals (a flipped body byte, a stripped trailer, a flipped
stream byte, a v9 file) are exercised by real runs and recorded in
`post_s_closure/notes.md` M-P4a -- a unit test cannot show that the
refusal happens BEFORE the record stream is truncated, which is the
property that matters.
"""
import hashlib
import importlib.util
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def _have_data():
    return (ROOT / "data" / "f_graphs" / "f_graph_6.parquet").exists()

ROOT = Path(__file__).resolve().parents[1]
# ONE module instance across every test file that imports this script.
# Re-`exec_module`ing it per file leaves `sys.modules["pipeline_prototype"]`
# pointing at the LAST copy while each file holds an earlier one, and the
# first in-process `main()` that forks a Pool then dies with
# "Can't pickle <function _pull_job>: it's not the same object as
# pipeline_prototype._pull_job" -- found by the mutation test for
# test_post_s_integration.py, which failed for that reason instead of the
# one under test.
pp = sys.modules.get("pipeline_prototype")
if pp is None:
    _spec = importlib.util.spec_from_file_location(
        "pipeline_prototype", ROOT / "scripts" / "pipeline_prototype.py")
    pp = importlib.util.module_from_spec(_spec)
    sys.modules["pipeline_prototype"] = pp
    _spec.loader.exec_module(pp)


def test_hashing_writer_digests_exactly_what_it_forwards():
    buf = io.BytesIO()
    w = pp._HashingWriter(buf, hashlib.blake2b(digest_size=16))
    for chunk in (b"", b"abc", bytes(range(256)), b"tail"):
        w.write(chunk)
    payload = b"abc" + bytes(range(256)) + b"tail"
    assert buf.getvalue() == payload
    assert w.h.digest() == hashlib.blake2b(payload,
                                           digest_size=16).digest()


def test_hash_prefix_takes_a_descriptor_not_a_name(tmp_path):
    """review round 2 (finding 1): hashing a PATHNAME and then reading the
    same name again lets an atomic replace between the two make the run
    consume a file it never checked — the missing_four rounds 6-8 lesson,
    one level out. The signature enforces the fix: it takes an open file
    and never resolves a name."""
    p = tmp_path / "stream.bin"
    body = bytes(range(256)) * 40
    p.write_bytes(body + b"written after the checkpoint")
    with open(p, "rb") as fh:
        for n in (0, 1, 255, len(body)):
            assert pp._hash_prefix(fh, n).hexdigest() == \
                hashlib.blake2b(body[:n], digest_size=16).hexdigest()
    with pytest.raises(TypeError):
        pp._hash_prefix(str(p), 10)          # a name is not accepted


def test_hash_prefix_refuses_a_short_file(tmp_path):
    p = tmp_path / "truncated.bin"
    p.write_bytes(b"only twenty-two bytes.")
    with open(p, "rb") as fh:
        with pytest.raises(SystemExit) as e:
            pp._hash_prefix(fh, 10_000)
    assert "shorter than" in str(e.value)


def test_hash_prefix_can_continue_a_chain(tmp_path):
    """A resumed writer carries the verified prefix's hasher on instead of
    starting a new chain -- otherwise the next checkpoint would pin a
    digest of the suffix only."""
    p = tmp_path / "stream.bin"
    p.write_bytes(b"prefix-bytes")
    with open(p, "rb") as fh:
        h = pp._hash_prefix(fh, 12)
    h.update(b"appended")
    assert h.hexdigest() == hashlib.blake2b(b"prefix-bytesappended",
                                            digest_size=16).hexdigest()


def test_trailer_geometry():
    assert len(pp._CKPT_MAGIC) == 16
    assert pp._CKPT_TRAILER_LEN == len(pp._CKPT_MAGIC) + 16
    # the magic must not look like pickle data, so a v9 file cannot be
    # mistaken for a trailered one
    assert pp._CKPT_MAGIC.endswith(b"\n")


def test_the_version_literal_is_defined_exactly_once():
    """The v8 -> v9 bump desynchronised two copies of this literal and the
    binary refused a checkpoint it had just written (review round 3
    follow-up). The rule is one module-level definition."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    assert len(re.findall(r"^_CKPT_VERSION = \d+", src, re.M)) == 1
    assert pp._CKPT_VERSION == 20


def test_the_resume_refusals_are_not_asserts():
    """review round 7 (finding 8): under `python -O` an `assert` vanishes.
    The loop and engine refusals must be explicit, like the config,
    registry and stream ones beside them."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    # round 19 moved the loop/engine/config refusals into the resume
    # HEADER region (before the root or stream is held); the window is
    # everything from the header read to the start of round 0
    body = src[src.index("    if resume:\n"):]
    body = body[:body.index("    phase_tag[0] = \"r0\"")]
    assert "assert _ck[" not in body
    for needed in ('is a checkpoint for loop', 'was written under engine'):
        assert needed in body
    # round 21: the body-structure acceptance tests are refusals too
    for gone in ("assert _ob_meta is not None", "assert _ob_seen[0] ==",
                 "assert opened.nbytes() ==", "assert _zb_seen[0] ==",
                 "assert zero_known.nbytes() =="):
        assert gone not in body, gone
    for needed in ("opened key set short", "opened table capacity moved",
                   "zero key set short", "zero table capacity moved",
                   "lacks the opened-key", "lacks the zero-key set",
                   "sections do not match its", "carries no section"):
        assert needed in body, needed


def test_procfs_reopen_is_independent_and_object_bound(tmp_path):
    """The property `_stream_reader()` rests on (review round 4 asked for
    committed evidence, and the first implementation of this was subtly
    wrong): `/proc/self/fd/N` gives a NEW open file description on the
    same inode, where `os.dup` shares the writer's offset.

    The dup version made `dump_s1_state` read b"" -- the writer sits at
    EOF -- and would have moved the writer's append position under it.
    """
    p = tmp_path / "stream.bin"
    w = open(p, "w+b")
    try:
        w.write(b"AAAABBBB")
        w.flush()
        w.seek(0, os.SEEK_END)

        d = os.fdopen(os.dup(w.fileno()), "rb")     # what NOT to do
        assert d.read(4) == b""                     # shares the offset
        d.close()

        r = open(f"/proc/self/fd/{w.fileno()}", "rb")
        assert r.read(4) == b"AAAA"                 # independent offset
        assert w.tell() == 8                        # writer untouched
        r.close()

        # and it stays bound to the inode when the NAME is replaced
        st = os.fstat(w.fileno())
        other = tmp_path / "other.bin"
        other.write_bytes(b"ZZZZZZZZ")
        os.replace(other, p)
        r2 = open(f"/proc/self/fd/{w.fileno()}", "rb")
        assert r2.read() == b"AAAABBBB"             # ours, not the new one
        assert os.fstat(r2.fileno()).st_ino == st.st_ino
        r2.close()
        assert p.read_bytes() == b"ZZZZZZZZ"        # the name is not ours
    finally:
        w.close()


def test_the_stream_lives_in_a_directory_the_run_owns():
    """review round 5 (finding 1): no sequence of syscalls makes
    check-then-remove safe in a SHARED directory -- POSIX unlinks names,
    not inodes -- and round 4's rename-first version moved the race to a
    predictable name while relocating a stranger's file on the way. v12
    owns the namespace instead: `mkdir` (fails if it exists) + `O_EXCL`,
    so every name inside is this run's, and teardown unlinks there and
    LEAVES the directory (round 9). Round 12: the root is the
    overridable `RECORDS_ROOT`, `data/` by default."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    make = src[src.index("            stream_dir = Path(_rroot) / "):]
    make = make[:make.index("    def consume(")]
    # round 14: created EXCLUSIVELY and relative to the HELD root
    assert "os.mkdir(stream_dir.name, dir_fd=_rdfd)" in make
    assert "exist_ok" not in make.split("def consume")[0].split("os.mkdir")[1][:80]
    assert "os.O_EXCL" in make
    assert "stream_path = stream_dir / _STREAM_FILE_NAME" in make
    # round 8 (finding 3): the directory is HELD, and the stream file is
    # created relative to it rather than by resolving the name again
    assert "_open_stream_dir(stream_dir, dir_fd=_rdfd)" in make
    assert "dir_fd=_stream_dfd" in make

    body = src[src.index("    def _drop_stream():"):]
    body = body[:body.index("    def _stream_reader():")]
    assert "os.replace(" not in body, "no rename dance (round 5)"
    # the inode check survives round 8's rewrite; it is now expressed
    # against the held directory rather than against the pathname
    i_stat = body.index("os.stat(_STREAM_FILE_NAME, dir_fd=_stream_dfd")
    i_cmp = body.index("== (_mine.st_dev,")
    i_unlink = body.index("os.unlink(_STREAM_FILE_NAME, dir_fd=_stream_dfd)")
    assert i_stat < i_cmp < i_unlink
    assert "stream_path.unlink()" not in body, \
        "round 8: nothing in the teardown resolves the pathname again"
    # round 9 (finding 1): and the now-empty directory is LEFT. `rmdir`
    # resolves a name in the shared `data/` parent, which nothing can
    # bind to the directory this run held — the tenth instance of the
    # class, and the one whose answer is to decline. (Comments stripped:
    # the prose here necessarily names `rmdir`.)
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.lstrip().startswith("#"))
    assert "os.rmdir(" not in code


def test_the_checkpoint_carries_the_stream_directory():
    """v12: a resume rebuilds the stream path from `stream_dir` +
    `stream_name`, so it reopens the file inside the directory the
    original run owned rather than a bare name in `data/`."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    assert '"stream_dir": (stream_path.parent.name' in src
    assert '_ck["stream_dir"]' in src
    # v13 (review round 13): and the root it lives under, checked on
    # resume BEFORE any path is built from the basename
    # round 14/15: the root's identity is derived FROM THE HELD
    # DESCRIPTOR (`/proc/self/fd`), never from the name -- not at import,
    # not at a save, not at the resume's comparison
    assert 'or ROOT / "data")\n' in src
    assert 'os.readlink(f"/proc/self/fd/{fd}")' in src
    assert '"records_root": _rroot,' in src
    assert src.count("RECORDS_ROOT.resolve()") == 0
    assert "_rdfd, _rroot = _root_dfd()" in src      # inside _hold_root()
    # round 18: the root is held only where the run is ENTITLED to it --
    # in the resume branch AFTER the checkpoint's acceptance tests, and
    # in the fresh branch right before it provisions its run directory
    i_hold_resume = src.index("                _hold_root()\n                _root_now = _rroot")
    # round 20: the resume's hold lives inside `_acquire_resumed_stream()`,
    # which is CALLED only after the body's structure, post-read digest,
    # Phase-P fields and frontier have been accepted
    i_def = src.index("            def _acquire_resumed_stream():")
    i_call = src.index("            _acquire_resumed_stream()\n            _stream_fh.truncate(")
    assert i_def < i_hold_resume < i_call
    for anchor in ('raise SystemExit(f"--resume: unknown section ',
                   "(body digest {_again.hex()} now vs",     # the POST-READ digest
                   'for _req in ("post_s_done", "post_s_log", "frontier",\n'
                   '                     "shard_merges"):',
                   "restored Phase-P frontier members are not"):
        assert i_hold_resume < src.index(anchor, i_hold_resume) < i_call, anchor
    assert "_acquire_resumed_stream()" not in src[i_def:i_call].replace("def _acquire_resumed_stream():", ""), \
        "the stream is acquired before the body is accepted"
    i_no_ckpt = src.index('raise SystemExit(f"--resume: no checkpoint at {resume}")')
    i_stream_decl = src.index("f\"--resume: checkpoint written with record_stream=\"")
    assert i_no_ckpt < i_stream_decl < i_hold_resume
    # round 19: and the loop, engine, config and root-field-presence
    # checks ALL precede the hold (they used to follow the stream open)
    for anchor in ('        if _ck["L"] != L:', '        if _ck["engine"] != _eng:',
                   "        if _cfg_ck != _ck_cfg:", '            if "records_root" not in _ck:'):
        assert src.index(anchor) < i_hold_resume, anchor
    # and the config tuple exists before the resume header is read
    assert src.index("    _ck_cfg = (sweeps, budget, r0_budget, exhaust,") < src.index("    if resume:\n")
    i_hold_fresh = src.index("        RECORDS_ROOT.mkdir(exist_ok=True)\n        _hold_root()")
    assert i_hold_fresh > src.index("    elif record_stream:")
    # round 16: `_root_dfd()` is READ-ONLY; the one `mkdir` of the root is
    # the fresh record-stream run's, in `main()`, guarded by `not resume`
    body = src[src.index("def _root_dfd():"):src.index("_G = {}")]
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.lstrip().startswith("#"))
    assert "RECORDS_ROOT.mkdir(" not in code and "os.mkdir(" not in code
    assert src.count("RECORDS_ROOT.mkdir(exist_ok=True)") == 1
    assert src.index("        RECORDS_ROOT.mkdir(exist_ok=True)\n        _hold_root()") \
        > src.index("    elif record_stream:")
    i_root = src.index('if _ck["records_root"] != _root_now:')
    i_path = src.index('stream_path = (Path(_rroot) / _ck["stream_dir"]')
    assert i_root < i_path
    # and every root-level operation goes through the HELD root
    assert "os.mkdir(stream_dir.name, dir_fd=_rdfd)" in src
    assert "_open_stream_dir(stream_dir, dir_fd=_rdfd)" in src
    assert "_open_stream_dir(stream_path.parent, dir_fd=_rdfd)" in src
    assert "stream_dir.mkdir()" not in src
    assert pp._CKPT_VERSION == 20


def test_the_root_identity_is_the_object_the_descriptor_holds(tmp_path,
                                                             monkeypatch):
    """review round 15 (finding 1) -- the SIXTEENTH instance. Round 14
    resolved the root's name once at import and opened the descriptor
    LATER by that name: a canonical directory A replaced by a symlink to
    B in between left the string authorising A while the descriptor and
    every `dir_fd` operation bound B. The identity is now read back from
    the descriptor itself.

    Deterministically: `RECORDS_ROOT` is A; `os.open` is hooked so that,
    at the instant the root is opened, A is renamed away and a symlink
    A -> B installed first (so a name resolved BEFORE the open says A,
    and the open follows into B); `_root_dfd()` must then report B --
    the object it holds -- and its descriptor must be B's."""
    a = (tmp_path / "A").resolve()
    b = (tmp_path / "B").resolve()
    a.mkdir(); b.mkdir()
    monkeypatch.setattr(pp, "RECORDS_ROOT", a)
    monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])
    real_open = os.open

    def swapping_open(path, *args, **kw):
        if str(path) == str(a) and not a.is_symlink():
            a.rename(tmp_path / "A_moved")
            a.symlink_to(b, target_is_directory=True)
        return real_open(path, *args, **kw)

    monkeypatch.setattr(os, "open", swapping_open)
    fd, canonical = pp._root_dfd()
    try:
        assert canonical == str(b), canonical
        st_fd, st_b = os.fstat(fd), os.stat(b)
        assert (st_fd.st_dev, st_fd.st_ino) == (st_b.st_dev, st_b.st_ino)
        assert canonical != str(a)
    finally:
        os.close(fd)
        monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])


def test_a_failed_readback_does_not_poison_the_root_cache(tmp_path,
                                                          monkeypatch):
    """review round 16 (finding 2): the cache used to be published before
    the fallible `os.readlink`, so a caught failure left `(fd, None)`
    behind and the next call returned it. The canonical name is computed
    first now, and the descriptor is closed on failure."""
    a = (tmp_path / "A").resolve(); a.mkdir()
    monkeypatch.setattr(pp, "RECORDS_ROOT", a)
    monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])
    real_readlink = os.readlink
    calls = []

    def failing_once(path, *args, **kw):
        calls.append(path)
        if len(calls) == 1:
            raise OSError("procfs unavailable, once")
        return real_readlink(path, *args, **kw)

    monkeypatch.setattr(os, "readlink", failing_once)
    with pytest.raises(OSError):
        pp._root_dfd()
    assert pp._ROOT_DFD == [None, None, None]      # nothing published
    fd, canonical = pp._root_dfd()                 # a clean retry
    try:
        assert canonical == str(a) and os.fstat(fd).st_ino == a.stat().st_ino
    finally:
        os.close(fd)
        monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])


def test_the_root_is_never_created_by_anything_but_a_fresh_stream_run(tmp_path):
    """review round 16 (finding 1) -- the SEVENTEENTH instance. `_root_dfd()`
    used to `mkdir` the root, so the provenance path created it before
    `main()` had validated anything, a `--no-record-stream` run created a
    root it never used, and a resume with a missing or foreign checkpoint
    created the root its checkpoint could not have named. Now: an absent
    root plus an invalid resume is REFUSED and the root stays absent; an
    absent root plus `--no-record-stream` completes and the root stays
    absent; only a fresh record-stream run provisions it."""
    absent = tmp_path / "records_absent"
    env = dict(os.environ, BOOTSTRAP_RULES_ENGINE=os.environ.get(
        "BOOTSTRAP_RULES_ENGINE", "pure"),
        BOOTSTRAP_RULES_RECORDS_ROOT=str(absent),
        BOOTSTRAP_RULES_OUT_DIR=str(tmp_path))
    base = [sys.executable, "-u", str(ROOT / "scripts" / "pipeline_prototype.py"),
            "7", "--procs=1", "--out-tag=ps_noroot"]
    # (a) a resume from a checkpoint that does not exist. `--checkpoint`
    # is passed too, because `--resume` alone is refused by argument
    # parsing before `main()` runs -- a refusal that cannot see the root
    # at all (which is how mutation 16 first SURVIVED this test).
    nope = tmp_path / "nope.pkl"
    r = subprocess.run(base + [f"--checkpoint={nope}", f"--resume={nope}"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0
    assert "does not exist" in r.stderr or "no checkpoint" in r.stderr, \
        r.stderr[-600:]
    assert not absent.exists(), "a refused resume CREATED the records root"
    # (b) no record stream at all
    if _have_data():
        r = subprocess.run(base + ["--no-record-stream"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:]
        assert "(none: --no-record-stream)" in r.stdout
        assert not absent.exists(), "a --no-record-stream run CREATED the root"
        # (c) and a fresh record-stream run is the one that provisions it
        r = subprocess.run(base, cwd=ROOT, env=env, capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stdout[-1500:]
        assert absent.is_dir()
        # round 17: and the artifact's provenance names the root the run
        # actually held -- not the None a pre-main() probe recorded for a
        # root that did not exist yet (the committed L = 8 gate artifact
        # of round 16 said `"records_root": null` while its log showed
        # the root being created and used)
        import json as _json
        art = _json.loads((tmp_path / "prototype_L7_ps_noroot.json").read_text())
        assert art["provenance"]["records_root"] == str(absent.resolve()), \
            art["provenance"]
        assert art["provenance"]["records_root_given"] == str(absent)


def test_provenance_neither_opens_nor_names_the_root_before_main_decides(
        tmp_path, monkeypatch):
    """review round 17 -- the EIGHTEENTH instance. `cli_provenance()` used
    to open the root (if it existed) before `main()` had decided whether
    the run has a record stream and provisioned the root if fresh: the
    descriptor cache was primed to whatever the name meant at
    provenance time, a `--no-record-stream` run opened a root it never
    uses, and an absent root was recorded as None for good.

    Three checks. (1) provenance on an existing root calls `_root_dfd()`
    zero times and records `records_root` as None with the given name
    beside it. (2) An in-process `--no-record-stream` run calls
    `_root_dfd()` zero times. (3) Provenance, then A renamed aside and
    recreated, then main()'s capture: the descriptor belongs to the NEW
    A, which is only possible if provenance primed nothing."""
    a = (tmp_path / "A").resolve(); a.mkdir()
    monkeypatch.setattr(pp, "RECORDS_ROOT", a)
    monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])
    calls = []
    real = pp._root_dfd

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(pp, "_root_dfd", counting)
    prov = pp.cli_provenance(["7", "--no-record-stream"])
    assert calls == [], "provenance opened the root"
    assert prov["records_root"] is None and prov["records_root_given"] == str(a)
    assert pp._ROOT_DFD == [None, None, None], "provenance primed the cache"
    # (3): the object main() will hold is the one that exists WHEN it
    # decides, not the one that existed at provenance time
    a.rename(tmp_path / "A_old")
    a.mkdir()
    fd, canonical = real()
    try:
        assert canonical == str(a)
        assert os.fstat(fd).st_ino == a.stat().st_ino
        assert os.fstat(fd).st_ino != (tmp_path / "A_old").stat().st_ino
    finally:
        os.close(fd)
        monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])
    if _have_data():
        # (2): a no-stream run, in-process, never reaches the root
        import contextlib, io
        monkeypatch.setattr(pp, "OUT", tmp_path)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = pp.main(7, 1, 1, 2, False, out_tag="ps_nostream_prov",
                         record_stream=False)
        assert ok and calls == [], "a --no-record-stream run opened the root"
        assert "(none: --no-record-stream)" in buf.getvalue()


def test_a_resume_does_not_open_the_root_before_its_checkpoint_is_accepted(
        tmp_path, monkeypatch):
    """review round 18 -- the NINETEENTH instance. `main()` opened the root
    before the resume's checkpoint had even been read, so a missing,
    corrupt or foreign checkpoint still opened the configured root, and
    a programmatic caller catching `SystemExit` kept the cached
    descriptor for the next call. This test pins the FIRST of the
    acceptance tests (a missing file); the source-order test pins the
    rest of the order (rounds 19 and 20)."""
    a = (tmp_path / "A").resolve(); a.mkdir()
    monkeypatch.setattr(pp, "RECORDS_ROOT", a)
    monkeypatch.setattr(pp, "_ROOT_DFD", [None, None, None])
    monkeypatch.setattr(pp, "OUT", tmp_path)
    calls = []
    real = pp._root_dfd
    monkeypatch.setattr(pp, "_root_dfd", lambda: (calls.append(1), real())[1])
    nope = tmp_path / "nope.pkl"
    with pytest.raises(SystemExit) as ex:
        pp.main(7, 1, 1, 2, False, out_tag="ps_early_root",
                checkpoint=str(nope), resume=str(nope))
    assert "no checkpoint" in str(ex.value)
    assert calls == [], "the root was opened before the checkpoint was read"
    assert pp._ROOT_DFD == [None, None, None], "a refused resume cached the root"


def test_the_flat_table_capacity_check_survives_python_O():
    """review round 22 (its probe, before the content filter cut the review
    off): `FlatDigestSet.empty_table()` checked the checkpoint-supplied
    capacity with an `assert`, so under `python -O` a 48-byte request
    built a table with cap 3 and mask 2. It raises now, optimised or not,
    and the resume turns it into a refusal."""
    import subprocess, sys
    for flag in ([], ["-O"]):
        r = subprocess.run(
            [sys.executable] + flag + ["-c",
             "import sys; sys.path.insert(0, 'scripts')\n"
             "from flat_digest_set import FlatDigestSet\n"
             "try:\n    FlatDigestSet.empty_table(48)\nexcept ValueError as e:\n"
             "    print('refused', e)\nelse:\n    print('ACCEPTED')"],
            cwd=ROOT, capture_output=True, text=True)
        assert r.stdout.startswith("refused"), (flag, r.stdout, r.stderr[-300:])
    src = (ROOT / "scripts" / "flat_digest_set.py").read_text()
    body = src[src.index("def empty_table"):src.index("def insert_blob")]
    assert "assert " not in body
    psrc = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    assert psrc.count("table metadata rejected") == 2
