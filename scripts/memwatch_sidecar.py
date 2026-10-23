#!/usr/bin/env python
"""l13_memory M-2.0b (scientific_log/l13_memory/evidence/m20b/PREREG_M20B.md):
the external memory sidecar of one target process. STDLIB ONLY (run with
`python -I -S`), OUTPUT-ONLY: it reads /proc and writes one JSON line.

  python -I -S memwatch_sidecar.py <target_pid> <period_s> <smaps_duty>

- every `period_s`: /proc/<pid>/status (RssAnon, RssFile, VmRSS, VmHWM): O(1)
  kernel counters, no page walk;
- /proc/<pid>/smaps_rollup (Pss_Anon, Pss_File, Private_Dirty, Rss), whose
  cost grows with the target's resident pages: at every MARK, and otherwise
  no more often than every max(period_s, d / smaps_duty), d the last read's
  duration, so smaps reads take at most `smaps_duty` of wall;
- stdin lines: "M<TAB>label<TAB>unix time" closes the current interval with
  a status and a smaps sample; "E" ends: a final sample, then ONE JSON line on
  stdout;
- the target gone (this process's parent pid changed, or /proc/<pid> absent)
  or stdin at EOF: the same final record, with `target_gone`;
- every failed read is counted (`failures`), never silently skipped.
"""
import json
import os
import resource
import select
import statistics
import sys
import time

STATUS = {b"RssAnon": "rss_anon", b"RssFile": "rss_file", b"VmRSS": "vm_rss", b"VmHWM": "vm_hwm"}
SMAPS = {b"Pss_Anon": "pss_anon", b"Pss_File": "pss_file", b"Private_Dirty": "private_dirty", b"Rss": "rss"}
PEAKED = ("rss_anon", "rss_file", "vm_rss", "pss_anon", "pss_file", "private_dirty", "rss")


def read_kv(path, keys):
    with open(path, "rb") as fh:
        data = fh.read()
    out = {}
    for ln in data.split(b"\n"):
        k, _, rest = ln.partition(b":")
        name = keys.get(k)
        if name is not None:
            out[name] = int(rest.split()[0]) * 1024
    if len(out) != len(keys):
        raise ValueError(f"{path}: {sorted(set(keys.values()) - set(out))} missing")
    return out


class Watch:
    def __init__(self, pid, period_s, smaps_duty):
        self.pid, self.period_s, self.smaps_duty = pid, period_s, smaps_duty
        self.status_path = f"/proc/{pid}/status"
        self.smaps_path = f"/proc/{pid}/smaps_rollup"
        self.peak = {k: 0 for k in PEAKED}
        self.last = {k: 0 for k in PEAKED}
        self.last["vm_hwm"] = 0
        self.iv = {k: 0 for k in PEAKED}
        self.iv_status = self.iv_smaps = 0
        self.status_samples = self.smaps_samples = 0
        self.failures = {"status": 0, "smaps": 0}
        self.status_times, self.smaps_s, self.smaps_max_s = [], 0.0, 0.0
        self.intervals = []
        self.next_smaps = 0.0

    def _take(self, vals):
        for k, v in vals.items():
            self.last[k] = v
            if k in self.peak:
                if v > self.peak[k]:
                    self.peak[k] = v
                if v > self.iv[k]:
                    self.iv[k] = v

    def status(self):
        t0 = time.perf_counter()
        try:
            vals = read_kv(self.status_path, STATUS)
        except (OSError, ValueError, IndexError):
            self.failures["status"] += 1
            return False
        finally:
            self.status_times.append(time.perf_counter() - t0)
        self._take(vals)
        self.status_samples += 1
        self.iv_status += 1
        return True

    def smaps(self):
        t0 = time.perf_counter()
        try:
            vals = read_kv(self.smaps_path, SMAPS)
        except (OSError, ValueError, IndexError):
            self.failures["smaps"] += 1
            return False
        finally:
            d = time.perf_counter() - t0
            self.smaps_s += d
            self.smaps_max_s = max(self.smaps_max_s, d)
            self.next_smaps = time.monotonic() + max(self.period_s, d / self.smaps_duty)
        self._take(vals)
        self.smaps_samples += 1
        self.iv_smaps += 1
        return True

    def mark(self, label, t_target):
        self.status()
        self.smaps()
        lag = time.time() - t_target if t_target is not None else None
        self.intervals.append({
            "label": label, **{f"{k}_peak": self.iv[k] for k in PEAKED},
            "pss_anon_end": self.last["pss_anon"], "rss_anon_end": self.last["rss_anon"],
            "vm_hwm": self.last["vm_hwm"], "smaps_samples": self.iv_smaps, "status_samples": self.iv_status,
            "mark_lag_s": round(lag, 6) if lag is not None else None})
        self.iv = {k: self.last[k] for k in PEAKED}      # the next interval starts at the current level
        self.iv_status = self.iv_smaps = 0

    def gone(self):
        return os.getppid() != self.pid or not os.path.exists(f"/proc/{self.pid}")

    def record(self, target_gone):
        ru = resource.getrusage(resource.RUSAGE_SELF)
        st = self.status_times
        return {"mechanism": "sidecar", "version": 1, "pid": self.pid, "period_s": self.period_s,
                "smaps_duty": self.smaps_duty,
                **{f"{k}_peak": self.peak[k] for k in PEAKED}, "vm_hwm": self.last["vm_hwm"],
                "samples": self.smaps_samples, "status_samples": self.status_samples,
                "failures": dict(self.failures), "target_gone": bool(target_gone),
                "sidecar": {"cpu_s": round(ru.ru_utime + ru.ru_stime, 4), "maxrss": ru.ru_maxrss * 1024,
                            "status_s": round(sum(st), 4), "status_max_s": round(max(st), 6) if st else None,
                            "status_median_s": round(statistics.median(st), 6) if st else None,
                            "smaps_s": round(self.smaps_s, 4), "smaps_max_s": round(self.smaps_max_s, 6)},
                "intervals": self.intervals}


def main(argv):
    pid, period_s, duty = int(argv[0]), float(argv[1]), float(argv[2])
    w = Watch(pid, period_s, duty)
    w.status()
    w.smaps()
    fd = sys.stdin.fileno()
    buf = b""
    next_status = time.monotonic() + period_s
    end = target_gone = False
    while not end:
        timeout = max(0.0, next_status - time.monotonic())
        r, _, _ = select.select([fd], [], [], timeout)
        if r:
            chunk = os.read(fd, 65536)
            if not chunk:
                target_gone = w.gone()
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line == b"E":
                    end = True
                    break
                parts = line.split(b"\t")
                if parts[0] == b"M" and len(parts) == 3:
                    try:
                        t = float(parts[2])
                    except ValueError:
                        t = None
                    w.mark(parts[1].decode(errors="replace"), t)
        now = time.monotonic()
        if not end and now >= next_status:
            if w.gone():
                target_gone = True
                break
            w.status()
            next_status = now + period_s
            if now >= w.next_smaps:
                w.smaps()
    if not target_gone:
        w.status()
        w.smaps()
    sys.stdout.write(json.dumps(w.record(target_gone)) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
