"""Fixed denominators, paired switch accounting and the absence of best-of-run selection."""
from types import SimpleNamespace

import pytest

from intentbench.studies import accounting, archive
from intentbench.studies.inventory import Inventory


def observation(speedup, *, state="same_run", ms=2.):
    return dict(source="input1", device="cpu", state=state,
                candidate_ms=ms, reference_ms=ms * speedup if speedup else None,
                speedup=speedup)


def test_product_families_never_hide_a_slow_coordinate_or_incomplete_tails():
    inv = Inventory()
    keys = [k for k, t in inv.plan.items() if k[0] == "product"]
    assert len(keys) == 204
    timed = [k for k in keys if not inv.plan[k]["check_only"]]
    assert len(timed) == 153
    for key in keys:
        inv.measurements[key] = ([observation(1.2)] if key in timed
                                 else [observation(None, state="verified", ms=None)])
    first = timed[0]
    family = inv.plan[first]["family"]
    def summary():
        groups = accounting.product_tables(inv)["product_families"]
        return next(r for r in groups if r["family"] == family)

    inv.measurements[first] = [observation(.90)]
    assert summary()["meets_targets"]
    inv.measurements[first] = [observation(.89999)]
    assert summary()["below_floor"] == 1 and summary()["meets_average"]
    assert not summary()["meets_targets"]
    inv.measurements[first].append(observation(4.0))
    assert summary()["geometric_mean"] is None
    for state in ("warning", "failed", "verified", "cpu_diagnostic"):
        inv.measurements[first] = [observation(None, state=state)]
        assert summary()["geometric_mean"] is None and not summary()["meets_targets"]
    inv.measurements[first] = [observation(1.2)]
    tail = next(k for k in keys if k not in timed and inv.plan[k]["family"] == family)
    del inv.measurements[tail]
    assert summary()["pending_checks"] == 1 and not summary()["meets_targets"]
    for key in timed:
        inv.measurements[key] = [observation(.99)]
    assert summary()["below_floor"] == 0 and not summary()["meets_average"]


def test_position_accounting_retains_switch_sides_and_never_invents_a_peer(monkeypatch):
    inv = Inventory()
    records = {r.key: r for r in archive.catalog()}
    originals = []
    for key, trial in inv.plan.items():
        if key[0] != "historical":
            continue
        for k in trial["records"]:
            r = records[k]
            if r.source == "passes":
                latency, reference, ratio = (4., None, None) if r.corpus == "off" else (2., None, 2.)
                inv.measurements[key] = [observation(1.5, state="paired")]
            elif r.source == "mlu" and not r.reference:
                latency, reference, ratio = 1., None, None
                inv.measurements[key] = [observation(None, state="single")]
            else:
                latency, reference, ratio = 1., 3., 3.
                inv.measurements[key] = [observation(4., state="paired")]
            originals.append((k, (r, latency, reference, ratio)))
    monkeypatch.setattr(accounting, "_submission_rows", lambda _: originals)
    tables = accounting.submission_tables(inv, None)
    positions = tables["historical_positions"]
    assert len(positions) == len({r["position"] for r in positions}) == 590
    assert sum(g["pairs"] for g in tables["historical_groups"]) == 539 + 22
    assert sum(r["meets_peer"] is True for r in positions) == 539
    assert sum(r["speedup"] is None and not r["arm"] for r in positions) == 7
    assert sum(r["arm"] == "off" and r["generated_ms"] == 3. and r["speedup"] is None
               for r in positions) == 22
    assert sum(r["arm"] == "on" and r["meets_submitted_ratio"] is False and
               r["at_least_as_fast"] for r in positions) == 22
    assert sum(r["meets_peer"] and r["at_least_as_fast"] is False
               for r in positions if r["meets_peer"] is not None) == 539
    key = next(k for k in inv.measurements if inv.plan[k]["family"] == "gpu")
    inv.measurements[key] = [observation(None, state="warning")]
    groups = accounting.submission_tables(inv, None)["historical_groups"]
    missing, = [g for g in groups if g["pairs"] < g["expected_pairs"]]
    assert missing["geometric_mean"] is None and missing["meets_average"] is None


def test_table5_keeps_displayed_ratio_and_measured_medians_separate(monkeypatch):
    record = SimpleNamespace(key="id", device="H100", corpus="x", target="cutile", source="table5")
    monkeypatch.setattr(archive, "originals", lambda _: [(record, 1.01, {})])
    attempt = dict(device="H100", case_id="x", status="pass", flashinfer_ms="1.012",
                   historical_intent_cutile_ms="1")
    monkeypatch.setattr(archive, "rows", lambda _: [attempt])
    assert dict(accounting._submission_rows("."))["id"][1:] == (1., 1.012, 1.01)
    attempt["status"] = "failed"
    with pytest.raises(ValueError, match="successful Table 5"):
        dict(accounting._submission_rows("."))
    monkeypatch.setattr(archive, "rows", lambda _: [attempt, attempt])
    with pytest.raises(ValueError, match="duplicate Table 5"):
        dict(accounting._submission_rows("."))
