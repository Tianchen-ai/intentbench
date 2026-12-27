"""Fixed study populations and independent latency, ratio and coverage checks."""
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean

from . import archive


def _observation(inventory, key):
    measurements = inventory.measurements.get(key, ())
    if len(measurements) == 1:
        return measurements[0]
    return dict(source="|".join(m["source"] for m in measurements),
                device="|".join(m["device"] for m in measurements),
                state="multiple_models" if measurements else "unrun",
                candidate_ms=None, reference_ms=None, speedup=None)


def product_tables(inventory):
    entries = []
    families = defaultdict(list)
    for key, t in inventory.plan.items():
        if key[0] != "product":
            continue
        obs = _observation(inventory, key)
        value = obs["speedup"]
        eligible = not t["check_only"] and obs["state"] in ("paired", "same_run") and value is not None
        row = dict(family=t["family"], name=t["name"], tier=t["tier"], target=t["target"],
                   baseline=t["baseline"], check_only=t["check_only"], **obs,
                   meets_floor=value >= 0.90 if eligible else None)
        families[t["family"]].append(row)
        entries.append(row)

    totals = []
    for family, members in families.items():
        timed = [m for m in members if not m["check_only"]]
        ratios = [m["speedup"] for m in timed if m["meets_floor"] is not None]
        missing_checks = sum(m["check_only"] and m["state"] != "verified" for m in members)
        complete = len(ratios) == len(timed) and bool(ratios)
        mean = geometric_mean(ratios) if complete else None
        failures = sum(m["meets_floor"] is False for m in timed)
        totals.append(dict(family=family, registered=len(members), performance=len(timed),
                           measured=len(ratios), below_floor=failures, pending_checks=missing_checks,
                           geometric_mean=mean, meets_average=mean >= 1. if complete else None,
                           meets_targets=complete and not missing_checks and not failures and mean >= 1.))
    return dict(product_positions=entries, product_families=totals)


def _ms(value):
    ms = float(value)
    if not isfinite(ms) or ms <= 0:
        raise ValueError("invalid submission latency")
    return ms


def _group(record, primary):
    if record.source == "gpu":
        scope = "primary" if record.task in primary else "supplementary"
        return "/".join((scope, *record.group))
    if record.source == "passes":
        return "Fig11/" + record.kernel
    if record.source == "table5":
        return "Table5/" + record.device + "/" + record.target
    if record.source == "mlu":
        return "MLU370/" + ("paired" if record.reference else "single")
    return record.device + "/" + record.reference


def _submission_rows(root):
    # Table 5 displays rounded ratios. Its actual medians are in the
    # successful FlashInfer attempts; keep both observations separately.
    attempts = {}
    for row in archive.rows(Path(root) / "data/flashinfer/results.csv"):
        key = row["device"], row["case_id"]
        if key in attempts:
            raise ValueError(f"duplicate Table 5 attempt {key}")
        attempts[key] = row
    for r, ratio, row in archive.originals(root):
        if r.source == "table5":
            attempt = attempts.get((r.device, r.corpus))
            if not attempt or attempt["status"] != "pass":
                raise ValueError(f"missing successful Table 5 attempt for {r.key}")
            candidate = _ms(attempt[f"historical_intent_{r.target}_ms"])
            reference = _ms(attempt["flashinfer_ms"])
        elif r.source == "passes":
            candidate, reference = _ms(row["latency_ms"]), None
        elif r.source == "mlu":
            candidate = _ms(row["generated_p50_ms"])
            reference = _ms(row["source_p50_ms"]) if row["source_p50_ms"] else None
        else:
            candidate, reference = _ms(row["generated_ms"]), _ms(row["reference_ms"])
        if ratio is not None and (not isfinite(ratio) or ratio <= 0):
            raise ValueError(f"invalid submitted ratio for {r.key}")
        if reference is not None and r.source != "table5" and not isclose(
                ratio, reference / candidate, rel_tol=2e-6):
            raise ValueError(f"inconsistent submission timing for {r.key}")
        yield r.key, (r, candidate, reference, ratio)


def submission_tables(inventory, root):
    originals = dict(_submission_rows(root))
    primary = archive.complete_gpu(archive.catalog())
    cells, groups, seen = [], defaultdict(list), set()
    for key, t in inventory.plan.items():
        if key[0] != "historical":
            continue
        obs = _observation(inventory, key)
        pair = t["family"] == "passes"
        if len(t["records"]) != (2 if pair else 1):
            raise ValueError("inconsistent historical position count")
        if pair:
            off, on = (originals[k] for k in t["records"])
            if (off[0].corpus, on[0].corpus) != ("off", "on") or not isclose(
                    off[1] / on[1], on[3], rel_tol=2e-6):
                raise ValueError("inconsistent submitted intervention")
        for position in t["records"]:
            if position in seen:
                raise ValueError(f"repeated historical position {position}")
            seen.add(position)
            rec, original, peer, ratio = originals[position]
            off_arm = pair and rec.corpus == "off"
            measured = obs["reference_ms" if off_arm else "candidate_ms"]
            generated = measured if obs["state"] in ("paired", "single") else None
            relative = generated / original if generated is not None else None
            if pair:
                peer = None if off_arm else off[1]
            current = obs["speedup"] if ratio is not None and obs["state"] == "paired" else None
            item = dict(position=position, group=_group(rec, primary), model=rec.device, target=rec.target,
                        name=rec.kernel, case=rec.case, arm=rec.corpus if pair else "",
                        source=obs["source"], state=obs["state"], submitted_ms=original,
                        generated_ms=generated, latency_over_submission=relative,
                        at_least_as_fast=relative <= 1. if relative is not None else None,
                        submitted_reference_ms=peer,
                        reference_ms=obs["reference_ms"] if not off_arm else None,
                        submitted_speedup=ratio, submitted_median_ratio=peer / original if peer else None,
                        speedup=current,
                        meets_submitted_ratio=current >= ratio if current is not None else None,
                        meets_peer=current >= 1. if current is not None and not pair else None)
            cells.append(item)
            groups[item["group"]].append(item)
    if seen != originals.keys():
        raise ValueError("mismatch between historical plan and submission positions")
    totals = []
    for group, members in groups.items():
        expected = [m["submitted_speedup"] for m in members if m["submitted_speedup"] is not None]
        measured = [m["speedup"] for m in members if m["speedup"] is not None]
        current = geometric_mean(measured) if expected and len(expected) == len(measured) else None
        original = geometric_mean(expected) if expected else None
        totals.append(dict(group=group, positions=len(members), expected_pairs=len(expected),
                           pairs=len(measured), timed=sum(m["generated_ms"] is not None for m in members),
                           slower=sum(m["at_least_as_fast"] is False for m in members),
                           lower_ratio=sum(m["meets_submitted_ratio"] is False for m in members),
                           below_peer=sum(m["meets_peer"] is False for m in members),
                           submitted_geomean=original, geometric_mean=current,
                           meets_average=current >= original if current is not None else None))
    return dict(historical_positions=cells, historical_groups=totals)
