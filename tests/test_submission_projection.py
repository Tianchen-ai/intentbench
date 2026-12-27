"""Exercise a portable comparison export without distributing the archived runs."""

import csv
from pathlib import Path
import runpy

import pytest

from intentbench.studies import archive


tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/prepare_submission_tables.py"))


def fixture_tables(root, *, attempts=24):
    for name, path in tool["FILES"].items():
        target = root / path
        target.parent.mkdir(exist_ok=True, parents=True)
        fields = tool["FIELDS"][name].split() + ["note", "error_recorded", "source_series"]
        n = (attempts if name == "attempts"
             else max(r.record for r in archive.catalog() if r.source == name))
        with target.open("w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            for i in range(n):
                w.writerow(dict(note="private", error_recorded="private", source_series="private",
                                **{k: v for k, v in dict(case_id=str(i), historical_intent_cutile_ms="0.007300",
                                                          status="error" if i >= 21 else "pass",
                                                          shared_gpu="True").items() if k in fields}))


def test_multicolumn_projection_preserves_failures_and_decimal_text(tmp_path):
    src, dst = tmp_path / "original", tmp_path / "readable"
    fixture_tables(src)
    tool["project"](src, dst)
    assert len(list(dst.rglob("*.csv"))) == 7
    assert all("private" not in x.read_text() for x in dst.rglob("*.csv"))
    rows = archive.rows(dst / tool["FILES"]["attempts"])
    assert [x["case_id"] for x in rows] == list(map(str, range(24)))
    assert [x["status"] for x in rows] == ["pass"] * 21 + ["error"] * 3
    assert all(x["shared_gpu"] == "True" and x["historical_intent_cutile_ms"] == "0.007300"
               for x in rows)
    with pytest.raises(FileExistsError):
        tool["prepare"](src, dst)


def test_projection_refuses_to_drop_an_unsuccessful_attempt(tmp_path):
    fixture_tables(tmp_path / "source", attempts=23)
    with pytest.raises(ValueError, match="attempt population"):
        tool["project"](tmp_path / "source", tmp_path / "dest")
