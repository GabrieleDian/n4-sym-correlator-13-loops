"""gpu_rewrite GR-8b (GR8B_PREREG.md §7): the memory of one end-game step, as the process tree's proportional set size.

    python pss_sample.py <out.json> [--every=2] -- <command ...>

Runs the command (stdout / stderr inherited) and, every --every seconds until it exits, sums over the command's
process tree (its pid and every descendant, from /proc/<pid>/task/*/children) the fields Pss_Anon, Pss_Shmem and
Pss_File of /proc/<pid>/smaps_rollup. The step's memory is the peak of Pss_Anon + Pss_Shmem; the file pages of
memory-mapped inputs (Pss_File) are reported apart, at that peak and at their own peak. Writes the json and exits with
the command's exit code. A process that exits between the listing and the read is skipped.
"""
import json
import os
import subprocess
import sys
import time

FIELDS = ("Pss_Anon", "Pss_Shmem", "Pss_File")


def tree(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as fh:
                    todo.extend(int(x) for x in fh.read().split())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return out


def sample(pid):
    tot = dict.fromkeys(FIELDS, 0)
    n = 0
    for p in tree(pid):
        try:
            with open(f"/proc/{p}/smaps_rollup") as fh:
                for ln in fh:
                    k, _, v = ln.partition(":")
                    if k in tot:
                        tot[k] += int(v.split()[0])
            n += 1
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return tot, n


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    k = argv.index("--")
    head, cmd = argv[:k], argv[k + 1:]
    out = head[0]
    every = float(next((a.split("=", 1)[1] for a in head[1:] if a.startswith("--every=")), 2))
    t0 = time.time()
    child = subprocess.Popen(cmd)
    peak, at_peak, file_peak, nproc_peak, samples = 0, None, 0, 0, 0
    while child.poll() is None:
        tot, n = sample(child.pid)
        samples += 1
        a = tot["Pss_Anon"] + tot["Pss_Shmem"]
        if a > peak:
            peak, at_peak = a, dict(tot)
        file_peak = max(file_peak, tot["Pss_File"])
        nproc_peak = max(nproc_peak, n)
        time.sleep(every)
    rc = child.wait()
    res = {"cmd": cmd, "exit": rc, "wall_s": round(time.time() - t0, 1), "every_s": every, "samples": samples,
           "peak_anon_shmem_kb": peak, "at_peak_kb": at_peak, "peak_file_kb": file_peak, "processes_peak": nproc_peak,
           "peak_anon_shmem_GB": round(peak * 1024 / 1e9, 3), "peak_file_GB": round(file_peak * 1024 / 1e9, 3)}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
