"""Most tests read the published data in data/f_graphs (`bash scripts/fetch_published.sh`, README "Data"), directly or
through the files built from it under data/. Without data/f_graphs, a test that fails on a missing file there (in the
test itself or in a script it runs) is reported as skipped, with this reason."""
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"
REASON = "needs the published data in data/f_graphs: bash scripts/fetch_published.sh"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None and not (DATA / "f_graphs").is_dir():
        msg = str(call.excinfo.value)
        if f"{DATA}/" in msg and ("No such file" in msg or "does not exist" in msg):
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), item.location[1], REASON)
