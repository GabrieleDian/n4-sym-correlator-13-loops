"""l13_memory M-2.0b (scientific_log/l13_memory/evidence/m20b/PREREG_M20B.md, E4):
the controls of the external memory sidecar (`scripts/memwatch_sidecar.py`,
`sharded.MemSidecar`). Frozen with the pre-registration, before the code.

positive / negative / spike detection / orphan exit / failure accounting /
label refusal / close semantics / rusage fields / the record's schema.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sharded as sh                                                      # noqa: E402

MiB = 1 << 20
SIDECAR = ROOT / "scripts" / "memwatch_sidecar.py"
IV_FIELDS = {"label", "pss_anon_peak", "pss_file_peak", "private_dirty_peak", "rss_peak", "rss_anon_peak",
             "rss_file_peak", "vm_rss_peak", "pss_anon_end", "rss_anon_end", "vm_hwm", "smaps_samples",
             "status_samples", "mark_lag_s"}
TOP_FIELDS = {"mechanism", "version", "period_s", "smaps_duty", "pss_anon_peak", "pss_file_peak",
              "private_dirty_peak", "rss_peak", "samples", "rss_anon_peak", "rss_file_peak", "vm_rss_peak",
              "vm_hwm", "status_samples", "failures", "inline_s", "sidecar", "intervals"}


def _readable():
    try:
        with open("/proc/self/smaps_rollup") as fh:
            return any(ln.startswith("Pss_Anon:") for ln in fh)
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _readable(), reason="no /proc/self/smaps_rollup with Pss_Anon")


def _touched(nbytes):
    b = bytearray(nbytes)
    b[::4096] = b"\x01" * len(range(0, nbytes, 4096))
    return b


def test_positive_negative_schema():
    mw = sh.MemSidecar(period_s=0.05)
    try:
        time.sleep(0.25)
        mw.mark("quiet")
        time.sleep(0.15)
        buf = _touched(256 * MiB)
        time.sleep(0.25)
        mw.mark("alloc")
        time.sleep(0.2)                       # the sidecar samples the mark before the free
        del buf
        time.sleep(0.15)
        mw.mark("after")
        time.sleep(0.15)
    finally:
        out = mw.close()
    assert TOP_FIELDS <= set(out), set(out) ^ TOP_FIELDS
    assert out["mechanism"] == "sidecar" and out["failures"] == {"status": 0, "smaps": 0}
    assert [iv["label"] for iv in out["intervals"]] == ["quiet", "alloc", "after"]
    for iv in out["intervals"]:
        assert IV_FIELDS <= set(iv), set(iv) ^ IV_FIELDS
        assert iv["smaps_samples"] >= 1 and iv["status_samples"] >= 1
    q, a = out["intervals"][0], out["intervals"][1]
    assert a["rss_anon_peak"] - q["rss_anon_end"] >= 240 * MiB
    assert a["pss_anon_end"] - q["pss_anon_end"] >= 240 * MiB
    assert q["rss_anon_peak"] - q["rss_anon_end"] < 32 * MiB
    assert out["rss_anon_peak"] >= a["rss_anon_peak"]
    assert 0 <= out["inline_s"] < 0.5
    assert out["sidecar"]["cpu_s"] >= 0 and out["sidecar"]["status_median_s"] >= 0


def test_spike_between_marks_is_caught():
    mw = sh.MemSidecar(period_s=0.05)
    try:
        time.sleep(0.2)
        mw.mark("before")
        time.sleep(0.1)
        buf = _touched(256 * MiB)
        time.sleep(0.8)                       # sixteen periods (l13_memory R2-fix F8: 0.3 s missed part
                                              # of the spike under load at M-6a.1's E6; the bound is unchanged)
        del buf
        time.sleep(0.2)
        mw.mark("spike")
        time.sleep(0.15)
    finally:
        out = mw.close()
    b, s = out["intervals"][0], out["intervals"][1]
    assert s["rss_anon_peak"] - b["rss_anon_end"] >= 240 * MiB
    assert s["rss_anon_end"] - b["rss_anon_end"] < 32 * MiB


def test_orphan_sidecar_exits():
    code = ("import os, signal, sys, time; sys.path.insert(0, %r); import sharded as sh; "
            "mw = sh.MemSidecar(period_s=0.1); print(mw.proc.pid, flush=True); time.sleep(0.2); "
            "os.kill(os.getpid(), signal.SIGKILL)") % str(ROOT / "scripts")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    pid = int(r.stdout.strip().splitlines()[0])
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            st = Path(f"/proc/{pid}/status").read_text()
        except FileNotFoundError:
            return
        if "\nState:\tZ" in st:
            return
        time.sleep(0.1)
    pytest.fail(f"sidecar {pid} still alive 5 s after its target was killed")


def test_vanished_target_is_counted():
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
            pid += 1
        except ProcessLookupError:
            break
        except PermissionError:
            pid += 1
    r = subprocess.run([sys.executable, "-I", "-S", str(SIDECAR), str(pid), "0.05", "0.05"],
                       input=b"", capture_output=True, timeout=30)
    rec = json.loads(r.stdout.decode().strip().splitlines()[-1])
    assert rec["target_gone"] is True
    assert rec["failures"]["status"] >= 1


def test_labels_and_close():
    mw = sh.MemSidecar(period_s=0.05)
    with pytest.raises(ValueError):
        mw.mark("a\tb")
    with pytest.raises(ValueError):
        mw.mark("a\nb")
    o1 = mw.close()
    o2 = mw.close()
    assert o1 == o2
    with pytest.raises(RuntimeError):
        mw.mark("late")


def test_rusage_fields():
    mw = sh.MemSidecar(period_s=0.05, rusage=True)
    try:
        time.sleep(0.1)
        mw.mark("one")
        time.sleep(0.1)
    finally:
        out = mw.close()
    iv = out["intervals"][0]
    for k in ("ru_maxrss_self", "ru_maxrss_children", "vm_hwm_target"):
        assert isinstance(iv[k], int) and iv[k] >= 0
    assert iv["ru_maxrss_self"] > 0 and iv["vm_hwm_target"] > 0
