"""The run lock and the teardown order — `post_s_closure/PLAN.md`
§*After the programme*, step 1.

Both properties under test are PRE-EXISTING defects, named by review
rounds 5 and 6 as inherited rather than introduced by that branch, and
recorded there as "whoever next opens the run-lifecycle contract":

  * two resumes of ONE checkpoint both validated, both truncated the
    record stream back to the same offset, both appended to it and both
    wrote the same `<ckpt>.tmp` — there is no `flock`/`lockf` anywhere in
    the pipeline and DUST is a shared filesystem, so the primitive is the
    one checkpoint v12 already uses for the stream directory: a name
    created `O_EXCL`;
  * `_drop_stream()` ran BEFORE the final artifact was written, so a
    crash in that window left no artifact and a checkpoint whose stream
    was gone — unresumable, with nothing to show for the run.

The lock REFUSES and never steals. That is the point, not an omission:
an automatic is-it-dead-then-remove is a check-then-act race in a shared
directory, which is the class that cost `post_s_closure` five review
rounds. So what is tested here is that the refusal is legible and that
the release touches only an inode this process opened.
"""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# ONE module instance across every test file that imports this script
# (see the note in tests/test_checkpoint_integrity.py).
pp = sys.modules.get("pipeline_prototype")
if pp is None:
    _spec = importlib.util.spec_from_file_location(
        "pipeline_prototype", ROOT / "scripts" / "pipeline_prototype.py")
    pp = importlib.util.module_from_spec(_spec)
    sys.modules["pipeline_prototype"] = pp
    _spec.loader.exec_module(pp)


@pytest.fixture(autouse=True)
def _no_leaked_locks():
    """Every test starts and ends with this process holding nothing."""
    pp._release_run_locks()
    yield
    pp._release_run_locks()


def _plant(lock, **over):
    body = {"host": os.uname().nodename, "pid": os.getpid(),
            "slurm_job_id": None, "taken": "2026-09-08T00:00:00+02:00",
            "argv": ["12", "--post-s-sweep"]}
    body.update(over)
    lock.write_text(json.dumps(body, indent=1) + "\n")


def _dead_pid():
    """A pid that certainly no longer exists on this host."""
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    return pid


def test_the_lock_is_taken_beside_the_checkpoint_and_released_at_exit(
        tmp_path):
    ck = tmp_path / "ck.pkl"
    lock = tmp_path / "ck.pkl.lock"
    pp._acquire_run_locks((str(ck), None))
    assert lock.exists()
    held = json.loads(lock.read_text())
    assert held["pid"] == os.getpid()
    assert held["host"] == os.uname().nodename
    pp._release_run_locks()
    assert not lock.exists()


def test_both_paths_are_locked_when_resume_and_checkpoint_differ(tmp_path):
    """The stream a resume rewrites is named by `--resume`; what it writes
    is named by `--checkpoint`. Locking only the second would let two
    resumes of one checkpoint truncate one stream, which is the defect."""
    a, b = tmp_path / "in.pkl", tmp_path / "out.pkl"
    pp._acquire_run_locks((str(b), str(a)))
    assert (tmp_path / "in.pkl.lock").exists()
    assert (tmp_path / "out.pkl.lock").exists()


def test_a_second_run_is_refused_and_the_message_names_the_holder(tmp_path):
    ck = tmp_path / "ck.pkl"
    _plant(tmp_path / "ck.pkl.lock", host="max-wn042", pid=4242,
           slurm_job_id="24461234")
    with pytest.raises(SystemExit) as e:
        pp._acquire_run_locks((str(ck), None))
    msg = str(e.value)
    assert "max-wn042" in msg and "4242" in msg
    assert "24461234" in msg and "squeue -j 24461234" in msg
    assert f"rm {tmp_path / 'ck.pkl.lock'}" in msg
    # and it did not silently take the lock anyway
    assert json.loads((tmp_path / "ck.pkl.lock").read_text())["pid"] == 4242


def test_a_live_holder_on_this_host_is_reported_as_live(tmp_path):
    _plant(tmp_path / "ck.pkl.lock")            # our own, very much alive
    with pytest.raises(SystemExit) as e:
        pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    assert "IS ALIVE" in str(e.value) and "Do NOT remove" in str(e.value)


def test_a_dead_holder_is_reported_as_dead_but_NOT_stolen(tmp_path):
    """The whole design decision in one assertion: the refusal says the
    holder looks dead and still refuses, because removing a name another
    process may hold is the check-then-act race of review round 5."""
    lock = tmp_path / "ck.pkl.lock"
    _plant(lock, pid=_dead_pid())
    with pytest.raises(SystemExit) as e:
        pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    assert "looks dead" in str(e.value)
    assert "Nothing is stolen automatically" in str(e.value)
    assert lock.exists()                        # untouched


def test_a_partial_acquisition_leaves_nothing_behind(tmp_path):
    """`a` is free and `b` is held: after the refusal `a` must be free
    again, or a failed launch poisons the next one."""
    _plant(tmp_path / "b.pkl.lock", host="elsewhere", pid=1)
    with pytest.raises(SystemExit):
        pp._acquire_run_locks((str(tmp_path / "a.pkl"),
                               str(tmp_path / "b.pkl")))
    assert not (tmp_path / "a.pkl.lock").exists()
    assert pp._RUN_LOCKS == []


def test_the_same_process_does_not_refuse_itself(tmp_path):
    """A second in-process `main()` on the same checkpoint is not a
    second RUN, and must not deadlock against its own lock."""
    ck = str(tmp_path / "ck.pkl")
    pp._acquire_run_locks((ck, None))
    pp._acquire_run_locks((ck, None))           # no raise
    assert len(pp._RUN_LOCKS) == 1


def test_release_leaves_a_lock_that_is_no_longer_ours_alone(tmp_path,
                                                            capsys):
    lock = tmp_path / "ck.pkl.lock"
    pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    lock.unlink()
    _plant(lock, host="somebody-else", pid=7)   # a different inode
    pp._release_run_locks()
    assert lock.exists()
    assert "different inode" in capsys.readouterr().out


def test_a_forked_child_does_not_release_the_parents_lock(tmp_path):
    """`multiprocessing` exits pool workers through `os._exit`, which
    skips `atexit`, so today no worker reaches the release. The failure
    if that ever changed is a child unlinking the parent's lock in the
    middle of a run, so the pid is checked rather than assumed."""
    lock = tmp_path / "ck.pkl.lock"
    pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    pid = os.fork()
    if pid == 0:
        try:
            pp._release_run_locks()
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert lock.exists()


def test_squeue_is_printed_for_a_SAME_HOST_holder_too(tmp_path):
    """Round 7, finding 4: the liveness branch used to swallow it, while
    the project notes and PIPELINE.md promise it whenever the lock carries a job
    id — so the documented recovery was unavailable in the one case an
    operator on the compute node actually meets."""
    _plant(tmp_path / "ck.pkl.lock", pid=_dead_pid(), slurm_job_id="99887")
    with pytest.raises(SystemExit) as e:
        pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    assert "looks dead" in str(e.value)
    assert "squeue -j 99887" in str(e.value)


def test_the_rm_the_refusal_prints_is_actually_runnable(tmp_path):
    """Round 7, finding 4: an unquoted path with a space made the
    'exact `rm`' a command that removes two different wrong things."""
    d = tmp_path / "with space"
    d.mkdir()
    _plant(d / "ck.pkl.lock", host="elsewhere", pid=1)
    with pytest.raises(SystemExit) as e:
        pp._acquire_run_locks((str(d / "ck.pkl"), None))
    assert f"rm '{d / 'ck.pkl.lock'}'" in str(e.value)


def test_a_lock_is_not_leaked_when_acquisition_fails_after_the_open(
        tmp_path, monkeypatch):
    """Round 7, finding 3: `os.open` succeeded and `os.fsync` raised, so
    the name existed and no entry did — a lock nothing would release."""
    lock = tmp_path / "ck.pkl.lock"
    boom = OSError("ENOSPC")

    def _fsync(fd):
        raise boom

    monkeypatch.setattr(pp.os, "fsync", _fsync)
    with pytest.raises(OSError):
        pp._acquire_run_locks((str(tmp_path / "ck.pkl"), None))
    assert not lock.exists()
    assert pp._RUN_LOCKS == []


def test_the_stream_lock_lives_in_the_directory_the_checkpoint_NAMES(
        tmp_path):
    """Round 7, finding 1 — the seventh instance of this branch's class.

    `<ckpt>.lock` guards a pathname; a copy or a hard link of the
    checkpoint has a different one and the SAME `stream_dir`, so two runs
    could take disjoint locks and truncate one stream. The exclusion has
    to be reachable identically from every alias, which means it lives
    where the stream does."""
    sd = tmp_path / "pipeline_records_L12_x"
    sd.mkdir()
    dfd = pp._open_stream_dir(sd)
    pp._acquire_stream_lock(dfd, sd)
    assert (sd / "records.lock").exists()
    with pytest.raises(SystemExit) as e:
        # a SECOND process reaching the same directory, whatever
        # checkpoint name it came in through
        pp._RUN_LOCKS.clear()
        pp._acquire_stream_lock(pp._open_stream_dir(sd), sd)
    assert "record stream" in str(e.value)
    assert str(sd / "records.lock") in str(e.value)


def test_a_symlinked_stream_directory_is_REFUSED_not_resolved(tmp_path):
    """Round 8, finding 3: locking `<dir>/records.lock` and opening
    `<dir>/records.bin` each resolved the pathname on their own, so a
    retargetable symlink could put the lock in A and the writes in B.
    Everything now happens relative to ONE held directory descriptor, and
    the descriptor is taken with `O_NOFOLLOW` — a run creates its own
    stream directory with `mkdir`, so a symlink there is never
    legitimate."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(SystemExit) as e:
        pp._open_stream_dir(link)
    assert "refuse" in str(e.value).lower()


def test_the_checkpoints_stream_fields_must_be_plain_basenames():
    """Round 8, finding 3: `stream_dir` and `stream_name` become a path,
    so they are checked to be basenames BEFORE they do."""
    pp._check_stream_names("pipeline_records_L9_x", "records.bin", "t")
    for bad_dir, bad_name in ((".." , "records.bin"),
                              ("a/b", "records.bin"),
                              ("", "records.bin"),
                              (None, "records.bin"),
                              ("ok", "elsewhere.bin"),
                              ("ok", "../records.bin")):
        with pytest.raises(SystemExit):
            pp._check_stream_names(bad_dir, bad_name, "t")


def test_the_stream_is_retired_while_its_lock_is_still_HELD():
    """Round 8, finding 2 — the EIGHTH instance. `_drop_stream()` used to
    release the lock and unlink afterwards, so in between a resume
    through a copied checkpoint could take the free lock and open a
    stream about to be deleted underneath it. "Lock free" and "stream
    exists" must never both be true.

    Asserted on source order because the interleaving it forbids cannot
    be produced from inside one process; the behavioural half is the
    crash/resume integration test, which exercises the same function."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    body = src[src.index("    def _drop_stream():"):]
    body = body[:body.index("    def _stream_reader():")]
    # CODE only. Source-order assertions in this file have matched a
    # COMMENT that names the thing they were looking for, twice, so the
    # comments come out first.
    body = "\n".join(ln for ln in body.splitlines()
                     if not ln.lstrip().startswith("#"))
    # `index`, not `rindex` (review round 9, finding 3): looking for the
    # LAST release let a mutation insert an EFFECTIVE release before the
    # unlink and keep the later one as a no-op, passing this assertion
    # and every end-state check. The early-return branch (`stream_w is
    # None`) is skipped, since there is no stream to retire there.
    tail = body[body.index("_mine = os.fstat"):]
    i_unlink = tail.index("os.unlink(_STREAM_FILE_NAME")
    # ANY call that can release the stream lock, not the one exact
    # spelling (review round 10, finding 4): searching for
    # `_release_run_locks([_stream_lock])` let a bare
    # `_release_run_locks()` — which releases the stream lock too — be
    # inserted before the unlink while the parameterised call stayed
    # behind it as a no-op, satisfying the assertion and every end-state
    # check. Mutation 9 is that mutation.
    releases = [m.start() for m in re.finditer(r"_release_run_locks\(", tail)]
    assert releases, "no release found at all"
    assert i_unlink < min(releases), \
        "the stream must be gone before ANY call that could free its lock"
    # round 9, finding 1: and the directory is NOT rmdir'd at all
    assert "os.rmdir(" not in body, \
        "rmdir resolves a name in a shared parent — round 9 forbids it"


def test_the_teardown_closes_the_stream_before_releasing_its_lock():
    """Round 8, finding 2, the sharper half: `atexit` released the stream
    lock with `stream_w` still open, so interpreter cleanup could flush
    this run's buffer into an inode another resume had locked."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    body = src[src.index("    def _run_teardown():"):]
    body = body[:body.index("    # Registered BEFORE the first lock")]
    assert body.index("stream_w.close()") < body.index("_release_run_locks()")


def test_the_artifact_is_replaced_atomically_and_fsynced(tmp_path,
                                                         monkeypatch):
    out = tmp_path / "a.json"
    synced = []
    real = pp.os.fsync
    monkeypatch.setattr(pp.os, "fsync",
                        lambda fd: (synced.append(os.fstat(fd).st_mode),
                                    real(fd))[1])
    pp._write_json_durably(out, '{"x": 1}')
    assert json.loads(out.read_text()) == {"x": 1}
    assert list(tmp_path.iterdir()) == [out]        # no temporary left
    # round 8's test assessment: "directory fsync removed" was not caught
    # because the test looked only at the contents. Both fsyncs are now
    # observed — one on a regular file, one on a DIRECTORY.
    import stat as _stat
    assert any(_stat.S_ISREG(m) for m in synced)
    assert any(_stat.S_ISDIR(m) for m in synced), \
        "the directory fsync is what makes the rename itself durable"


def test_emit_sized_writes_go_through_the_same_durable_route(tmp_path):
    """Round 8, finding 4: `--emit` is the pipeline's product and the
    input of the required W-8 census, and it was a plain `open(..,'w')`
    — hence a streaming context manager rather than a string helper."""
    out = tmp_path / "emit.tsv"
    with pp.durable_write(out) as fh:
        for i in range(1000):
            fh.write(f"{i}\tinherit\t1\n")
    assert out.read_text().count("\n") == 1000
    assert list(tmp_path.iterdir()) == [out]
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    assert "with durable_write(emit) as fh:" in src


def test_a_failed_artifact_write_leaves_no_partial_file(tmp_path,
                                                        monkeypatch):
    """Round 7, finding 2: the point of the durable write is that the
    stream is destroyed only after the artifact is committed, so a failed
    write must not look like a committed one."""
    out = tmp_path / "a.json"
    out.write_text('{"old": true}')

    def _boom(fd):
        raise OSError("EIO")

    monkeypatch.setattr(pp.os, "fsync", _boom)
    with pytest.raises(OSError):
        pp._write_json_durably(out, '{"new": true}')
    assert json.loads(out.read_text()) == {"old": True}
    assert list(tmp_path.iterdir()) == [out]        # temporary cleaned up


def test_main_locks_BOTH_the_checkpoint_and_the_resume_path(monkeypatch):
    """review round 7's test assessment: the two-path test called
    `_acquire_run_locks` directly, so a `main()` that locked only
    `checkpoint` would have passed it. This one watches `main`."""
    seen = []

    def _spy(paths):
        seen.append(tuple(paths))
        raise SystemExit("stop here")

    monkeypatch.setattr(pp, "_acquire_run_locks", _spy)
    with pytest.raises(SystemExit):
        pp.main(7, 1, 1, 2, False, checkpoint="/tmp/ck-a.pkl",
                resume="/tmp/ck-b.pkl")
    assert seen == [("/tmp/ck-a.pkl", "/tmp/ck-b.pkl")]


def test_the_checkpoint_tmp_is_per_process():
    """A fixed `<ckpt>.tmp` was the second half of the same defect: two
    writers interleaving into one name."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    assert 'Path(str(checkpoint) + ".tmp")' not in src
    assert '.tmp-{os.uname().nodename}-{os.getpid()}' in src
    assert "tmp = _ck_tmp" in src


def test_the_record_stream_is_dropped_AFTER_the_final_artifact_write():
    """The ordering fix, asserted where it can fail: source position of
    the surviving `_drop_stream()` call against the artifact write it used
    to precede. A crash between them used to cost both the artifact and
    the ability to resume."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    tail = src[src.index("    _probe_costs = {"):]
    i_art = tail.index('OUT.joinpath(f"prototype_L{L}{suffix}.json")')
    # the CALL, at statement position — not the several comments that
    # name the function (which is how the first version of this test
    # started passing for the wrong reason)
    i_drop = tail.index("\n    _drop_stream()")
    assert i_art < i_drop, "the artifact must exist before the stream goes"
    assert tail.index("return ok") > i_drop


def test_the_stream_file_is_opened_with_O_NOFOLLOW_and_checked_regular():
    """Round 9, finding 2: binding the DIRECTORY still let the LEAF
    escape. A crashed run's `records.bin` replaced by a symlink pointing
    out of the locked directory would be locked in A and truncated in B —
    round 8's finding one level down."""
    src = (ROOT / "scripts" / "pipeline_prototype.py").read_text()
    blk = src[src.index("            _sfd = os.open(_STREAM_FILE_NAME"):]
    blk = blk[:blk.index('_stream_fh = os.fdopen(_sfd')]
    assert "os.O_NOFOLLOW" in blk
    assert "S_ISREG" in blk and "raise SystemExit" in blk
    # and the teardown does not follow one either
    body = src[src.index("    def _drop_stream():"):]
    body = body[:body.index("    def _stream_reader():")]
    assert "follow_symlinks=False" in body
