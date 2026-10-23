#!/usr/bin/env python
"""l13_memory MG-1 (scientific_log/l13_memory/evidence/mg/PREREG_MG.md): the memory guard of
one task. STDLIB ONLY (run with `python -I -S`).

  python -I -S memguard.py <target_pid> <limit_bytes> <period_s> <step_dir> <shard> <attempt> [<trip_after_s>]

- every `period_s`: the node's used memory, MemTotal - MemAvailable from /proc/meminfo (the
  path is MEMGUARD_MEMINFO when set: test-only, not a pipeline control). It is node-wide, so
  it sees every task on the node and the operating system;
- the effective limit is min(limit_bytes, MemTotal); after `trip_after_s` (the test hook) 0;
- after the first read: one line `READY <json>`; a guard that cannot read prints
  `NOT READY <reason>` and exits 2;
- used > the effective limit is a TRIP: the attempt's result marker
  result_shard<shard>.a<attempt>.json is created O_EXCL in <step_dir> (kind "refusal", rc 3,
  reason "MEMORY GUARD: ..."); if it already exists (the task ended on its own) nothing more
  happens; otherwise the target is stopped (SIGSTOP), its descendants listed, and the target
  and every descendant but this process SIGKILLed. The record (with `killed`) then goes to
  stdout and, as "MEMORY GUARD record <json>", to stderr -- the attempt's own log;
- stdin "E": the record on stdout, exit 0. Stdin at EOF ends the commands, not the guard: it
  keeps guarding until "E", a trip or its target gone (gone, a zombie, or this process's
  parent changed).
"""
import json
import os
import resource
import select
import signal
import sys
import time

GiB = 1 << 30


def read_meminfo(path):
    with open(path, "rb") as fh:
        data = fh.read()
    total = avail = None
    for ln in data.split(b"\n"):
        if ln.startswith(b"MemTotal:"):
            total = int(ln.split()[1]) * 1024
        elif ln.startswith(b"MemAvailable:"):
            avail = int(ln.split()[1]) * 1024
    if total is None or avail is None:
        raise ValueError(f"{path}: no MemTotal / MemAvailable")
    return total, avail


def _stat(pid):
    """-> (state, ppid) of a pid, from /proc/<pid>/stat (the comm may hold spaces)."""
    with open(f"/proc/{pid}/stat", "rb") as fh:
        s = fh.read()
    rest = s[s.rindex(b")") + 2:].split()
    return rest[0].decode(), int(rest[1])


def descendants(root, me):
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            _st, ppid = _stat(d)
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    out, stack, seen = [], [root], {root}
    while stack:
        for c in kids.get(stack.pop(), []):
            if c != me and c not in seen:
                seen.add(c)
                out.append(c)
                stack.append(c)
    return out


def target_gone(target, parent0):
    if os.getppid() != parent0:
        return True
    try:
        return _stat(target)[0] in ("Z", "X")
    except (OSError, ValueError, IndexError):
        return True


def main(argv):
    if len(argv) not in (6, 7):
        print("NOT READY usage: memguard.py <target_pid> <limit_bytes> <period_s> <step_dir> <shard> <attempt> "
              "[<trip_after_s>]", flush=True)
        return 2
    try:
        target, limit, period = int(argv[0]), int(argv[1]), float(argv[2])
        step_dir, shard, attempt = argv[3], int(argv[4]), int(argv[5])
        trip_after = float(argv[6]) if len(argv) == 7 else None
        if limit < 0 or period <= 0 or (trip_after is not None and trip_after < 0):
            raise ValueError("limit >= 0, period > 0, trip_after >= 0")
    except ValueError as e:
        print(f"NOT READY bad arguments {argv!r}: {e}", flush=True)
        return 2
    path = os.environ.get("MEMGUARD_MEMINFO") or "/proc/meminfo"
    me, parent0 = os.getpid(), os.getppid()
    t0, t0m = time.time(), time.monotonic()
    try:
        total, avail = read_meminfo(path)
    except (OSError, ValueError) as e:
        print(f"NOT READY cannot read {path}: {e!r}", flush=True)
        return 2
    used = total - avail
    host = os.uname().nodename
    rec = {"mechanism": "memguard", "version": 1, "pid": me, "target_pid": target, "host": host,
           "limit_bytes": limit, "memtotal_bytes": total, "effective_bytes": min(limit, total),
           "period_s": period, "trip_after_s": trip_after, "t_start": round(t0, 3),
           "used_start_bytes": used, "max_used_bytes": used, "t_max": round(t0, 3),
           "samples": 1, "failures": 0, "tripped": False, "killed": 0, "target_gone": False}

    def finish():
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rec["cpu_s"] = round(ru.ru_utime + ru.ru_stime, 4)
        rec["wall_s"] = round(time.monotonic() - t0m, 3)
        return rec

    def say(stream, line):
        try:
            stream.write(line + "\n")
            stream.flush()
        except (OSError, ValueError):
            pass

    say(sys.stdout, "READY " + json.dumps({"pid": me, "limit_bytes": limit, "memtotal_bytes": total,
                                           "effective_bytes": rec["effective_bytes"], "used_bytes": used}))
    stdin_open = True
    while True:
        eff = rec["effective_bytes"]
        hooked = trip_after is not None and time.monotonic() - t0m >= trip_after
        if hooked:
            eff = 0
        if used > eff:
            rec["tripped"] = True
            rec["t_trip"] = round(time.time(), 3)
            reason = (f"MEMORY GUARD: node {host} used {used / GiB:.2f} GiB > the limit {eff / GiB:.2f} GiB "
                      f"(MemTotal {total / GiB:.2f} GiB, the coordinator's limit {limit / GiB:.2f} GiB"
                      + (f", the test hook after {trip_after} s" if hooked else "")
                      + f"); task pid {target} and its descendants are stopped before the kernel's "
                      f"out-of-memory killer")
            marker = {"rc": 3, "kind": "refusal", "reason": reason, "t_done": round(time.time(), 3),
                      "host": host, "mem_guard": dict(finish())}
            kill = True
            try:
                dfd = os.open(step_dir, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    fd = os.open(f"result_shard{shard}.a{attempt}.json",
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=dfd)
                except FileExistsError:
                    kill = False                    # the task ended on its own: never kill it
                else:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(json.dumps(marker, sort_keys=True, separators=(",", ":")).encode())
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError as e:
                rec["marker_error"] = repr(e)       # the node comes first: kill anyway
            if kill:
                try:
                    os.kill(target, signal.SIGSTOP)
                except OSError:
                    pass
                victims = [target] + descendants(target, me)
                for p in victims:
                    try:
                        os.kill(p, signal.SIGKILL)
                        rec["killed"] += 1
                    except OSError:
                        pass
            line = json.dumps(finish())
            say(sys.stdout, line)
            say(sys.stderr, "MEMORY GUARD record " + line)
            return 0
        if target_gone(target, parent0):
            rec["target_gone"] = True
            say(sys.stdout, json.dumps(finish()))
            return 0
        if stdin_open:
            r, _, _ = select.select([sys.stdin], [], [], period)
            if r:
                cmd = sys.stdin.readline()
                if not cmd:
                    stdin_open = False              # EOF ends the commands, not the guard
                elif cmd.strip() == "E":
                    say(sys.stdout, json.dumps(finish()))
                    return 0
        else:
            time.sleep(period)
        try:
            total_now, avail = read_meminfo(path)
            used = total_now - avail
            rec["samples"] += 1
            if used > rec["max_used_bytes"]:
                rec["max_used_bytes"] = used
                rec["t_max"] = round(time.time(), 3)
        except (OSError, ValueError):
            rec["failures"] += 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
