"""scripts/fishnet_paper_files.py ancillary (docs/REPRODUCE.md, step 6): the inputs rebuilt from the shipped
paper/anc/fishnet_certificate.json give that file back, and the writer refuses a failed independent check or a
right-hand side that is not the published coefficient. No data needed."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANC = ROOT / "paper" / "anc" / "fishnet_certificate.json"


def inputs():
    """(report, check, published) as fishnet_local_system.py, fishnet_certificate_check.py and
    fishnet_published_check.py write them, from the ancillary file."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from fishnet_paper_files import rhs_digest
    anc = json.loads(ANC.read_text())
    dig = {nm: g["digest"] for nm, g in anc["graphs"].items()}
    comb, pub = [], {}
    for e in anc["equations"]:
        c = dict(members={dig[nm]: w for nm, w in e["members"].items()}, y=e["multiplier"], rhs=e["rhs"],
                 kind=e["image"])
        if e["image"] == "planar":
            p = e["image_published"]
            c["rhs_digest"] = rhs_digest(p["Dial"], p["Numerator"])
            pub[c["rhs_digest"]] = dict(dial=p["Dial"], numerator=p["Numerator"], published=p["coefficient"])
        comb.append(c)
    report = dict(seeds={dig[nm]: nm for nm in ("G", "A", "B")}, certificates=dict(G=dict(combination=comb)))
    mg = {}
    for g in anc["graphs"].values():
        adj = {}
        for a, b in g["denominator_edges"]:
            adj[(a, b)] = adj.get((a, b), 0) + 1
        for a, b in g["numerator_edges"]:
            adj[(a, b)] = adj.get((a, b), 0) - 1
        mg[g["digest"]] = sorted([list(k), v] for k, v in adj.items())
    n = len(comb)
    sys.path.insert(0, str(ROOT / "scripts"))
    from fishnet_paper_files import combination_sha256
    check = dict(G=dict(combination_sha256=combination_sha256(comb), equations=n, found=n, identical_under_unpinch=n,
                        certificate_sum_is_unit_vector=True, value="3", member_graphs=mg))
    return anc, report, check, pub


def write(tmp_path, report, check, pub):
    for name, obj in (("report", report), ("check", check), ("published", pub)):
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    out = tmp_path / "anc.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "fishnet_paper_files.py"), "ancillary",
                        f"--report={tmp_path / 'report.json'}", f"--check={tmp_path / 'check.json'}",
                        f"--published={tmp_path / 'published.json'}", f"--out={out}"],
                       capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, BOOTSTRAP_RULES_ENGINE="nauty", PYTHONHASHSEED="0"))
    return p, out


def test_the_ancillary_file_is_rebuilt_from_its_inputs(tmp_path):
    anc, report, check, pub = inputs()
    p, out = write(tmp_path, report, check, pub)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(out.read_text()) == anc


def _found_14(r, c, p):
    c["G"]["found"] -= 1


def _not_identical(r, c, p):
    c["G"]["identical_under_unpinch"] -= 1


def _not_a_unit_vector(r, c, p):
    c["G"]["certificate_sum_is_unit_vector"] = False
    c["G"]["value"] = None


def _another_value(r, c, p):
    c["G"]["value"] = "4"


def _published_999(r, c, p):
    for v in p.values():
        v["published"] = "999"


def _nonplanar_rhs(r, c, p):
    # the check re-bound to the changed combination, so that the right-hand side's own check is what refuses
    e = next(e for e in r["certificates"]["G"]["combination"] if e["kind"] != "planar")
    e["rhs"] = "1"
    sys.path.insert(0, str(ROOT / "scripts"))
    from fishnet_paper_files import combination_sha256
    c["G"]["combination_sha256"] = combination_sha256(r["certificates"]["G"]["combination"])


def _graphs_swapped(r, c, p):
    # G's and A's edges exchanged in the check's member graphs: the combination and the check's status unchanged
    mg = c["G"]["member_graphs"]
    g, a = (next(d for d, nm in r["seeds"].items() if nm == x) for x in ("G", "A"))
    mg[g], mg[a] = mg[a], mg[g]


def _stale_check(r, c, p):
    # two unit-weight members exchanged between equations 2 and 3 (equal multipliers): the same counts and the same
    # total, another combination than the one the check re-derived
    e2, e3 = r["certificates"]["G"]["combination"][1:3]
    assert e2["y"] == e3["y"]
    a = next(m for m in e2["members"] if m not in e3["members"])
    b = next(m for m in e3["members"] if m not in e2["members"])
    e2["members"][b] = e2["members"].pop(a)
    e3["members"][a] = e3["members"].pop(b)


def _rhs_rows_swapped(r, c, p):
    # two published images' Dial and numerator exchanged, their coefficients left in place
    a, b = sorted(p)[:2]
    for k in ("dial", "numerator"):
        p[a][k], p[b][k] = p[b][k], p[a][k]


@pytest.mark.parametrize("mutate", [_found_14, _not_identical, _not_a_unit_vector, _another_value, _published_999,
                                    _nonplanar_rhs, _stale_check, _graphs_swapped, _rhs_rows_swapped],
                         ids=lambda f: f.__name__.strip("_"))
def test_the_ancillary_writer_refuses_a_failed_check(tmp_path, mutate):
    _, report, check, pub = inputs()
    report, check, pub = copy.deepcopy(report), copy.deepcopy(check), copy.deepcopy(pub)
    mutate(report, check, pub)
    p, out = write(tmp_path, report, check, pub)
    assert p.returncode != 0 and "refusal" in p.stdout + p.stderr, p.stdout + p.stderr
    assert not out.exists()


def test_the_certificate_check_fails_unless_every_equation_is_re_derived():
    sys.path.insert(0, str(ROOT / "scripts"))
    from fishnet_certificate_check import certified
    ok = dict(equations=15, found=15, identical_under_unpinch=15, certificate_sum_is_unit_vector=True, value="3")
    assert certified(ok)
    for k, v in (("found", 14), ("identical_under_unpinch", 14), ("certificate_sum_is_unit_vector", False),
                 ("value", None), ("equations", 0)):
        bad = dict(ok, **{k: v})
        if k == "equations":
            bad.update(found=0, identical_under_unpinch=0)
        assert not certified(bad), k
