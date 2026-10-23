"""barren_fibres B-9, round-12 fix S4: the per-barrier STATE IDENTITIES of
an owner-resident run, read from its own records. Probe-side; it reads and
never writes.

For every round directory with a CLOSED.json, in index order: the tag, the
fresh records (`counters.records`), and, for a barrier that publishes K,
the roots

  opened_root / registered_root / dropped_root =
      sha256( concat over owners o of bytes.fromhex(K[o] manifest's
              projection.roles[<role>].sha256) )[:16]

where each K attempt manifest is verified against the CLOSED record's
`manifest_sha` before it is read. Manifests are never reclaimed, so this
works under --reclaim. It is the same construction as
`scripts/probe_b9_predict_v3.roots`: sha256 of each owner's sorted key file.

Usage (library): identities(run_dir) -> {"N": N, "barriers": [...]}
CLI: b9_run_identities.py RUN_DIR [--out=JSON]
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROUND_RE = re.compile(r"^round(\d{3})_(\w+)$")
ROLES = {"opened": "opened.keys", "registered": "registered.keys", "dropped": "dropped.keys"}


class Malformed(Exception):
    pass


def identities(run_dir):
    run_dir = Path(run_dir)
    rounds = sorted((int(m.group(1)), n) for n in os.listdir(run_dir)
                    if (m := ROUND_RE.match(n)) and (run_dir / n / "CLOSED.json").is_file())
    out, N = [], None
    for _i, name in rounds:
        rec = json.loads((run_dir / name / "CLOSED.json").read_text())
        ks = (rec.get("attempts") or {}).get("K")
        entry = {"barrier": name, "tag": rec.get("tag"),
                 "records": int(rec["counters"]["records"]), "roots": None}
        if ks:
            if N is None:
                N = len(ks)
            elif N != len(ks):
                raise Malformed(f"{name}: {len(ks)} K attempts, earlier {N}")
            per = {r: hashlib.sha256() for r in ROLES}
            for o, e in enumerate(ks):
                mp = Path(e["dir"]) / "manifest.json"
                raw = mp.read_bytes()
                if hashlib.sha256(raw).hexdigest() != e["manifest_sha"]:
                    raise Malformed(f"{name}: K[{o}] manifest does not hash to its CLOSED binding")
                roles = json.loads(raw)["projection"]["roles"]
                for r, role in ROLES.items():
                    per[r].update(bytes.fromhex(roles[role]["sha256"]))
            entry["roots"] = {r: h.hexdigest()[:16] for r, h in per.items()}
        out.append(entry)
    return {"N": N, "barriers": out}


if __name__ == "__main__":
    d = identities(sys.argv[1])
    s = json.dumps(d, indent=1)
    o = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--out=")), None)
    if o:
        Path(o).write_text(s)
    print(s)
