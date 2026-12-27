"""Schedule controls are fixed before any launch measurement."""
from copy import deepcopy

import pytest
from intentbench.studies import ranking


def sample_pool(count=11):
    return [dict(structure=str(index // 3), row_id=index % 3) for index in range(count)]


@pytest.mark.parametrize("cap", [2, 4])
def test_uniform_uses_complete_choices_without_ranking_or_an_incumbent(cap):
    pool = sample_pool()
    plans = ranking.draws(pool, cap)
    assert plans == ranking.draws(list(reversed(pool)), cap)
    for seed, group in plans.items():
        assert len(set(map(ranking.key, group))) == cap
        assert all(item in pool for item in group)
        assert ranking.strategies(pool, cap)["single-" + seed]["fixed"] == group[0]
    assert any(pool[0] not in group for group in plans.values())
    assert all(len(x) == 2 for x in ranking.draws(sample_pool(2), cap).values())
    with pytest.raises(ValueError):
        ranking.draws(pool * 2, cap)


def controls():
    pool = sample_pool()
    rows = {}
    replay = []
    times = []
    for label, setting in ranking.strategies(pool, 4).items():
        if setting and "fixed" in setting:
            entries = [setting["fixed"]]
        elif setting and "candidates" in setting:
            entries = setting["candidates"]
        else:
            entries = pool[:{"guided": 4, "default": 3, "model": 1, "expanded": 8}[label]]
        winner = entries[-1]
        row = dict(pair=winner, selection={"runtime_identity": {
            "structures": {"test": winner["structure"]}, "row_id": winner["row_id"]}})
        if winner not in times:
            times.append(winner)
            replay.append(dict(**row, rounds=[dict(round=i, median_ms=2.) for i in range(5)],
                               contended=False))
        rows[label] = dict(**row, entries=[dict(p, samples_us=[2.]) for p in entries],
                           replay=times.index(winner))
    return dict(program="operator", target="triton", family="test", case="case",
                policies=rows, pool=pool, budget=4, replay=replay)


def test_replay_can_naturally_share_a_winner():
    data = controls()
    info = ranking.summarize(data)
    assert info["single_over_model"] == info["uniform_over_guided"] == 1
    assert info["default_attempts"] == 3 and info["guided_attempts"] == 4
    assert info["guided_ties"] == len(ranking.SEEDS)


def test_reject_winner_injection_and_unmatched_budget():
    data = controls()
    label = "uniform-" + str(ranking.SEEDS[0])
    data["policies"][label]["entries"].reverse()
    with pytest.raises(ValueError, match="independent draw"):
        ranking.summarize(data)
    data = controls()
    data["policies"]["guided"]["entries"].pop(0)
    with pytest.raises(ValueError, match="unequal budgets"):
        ranking.summarize(data)


def test_require_actual_matching_replay_and_complete_trials():
    data = controls()
    record = data["replay"][0]
    record["selection"] = deepcopy(record["selection"])
    record["selection"]["runtime_identity"]["row_id"] += 1
    with pytest.raises(ValueError, match="configuration changed"):
        ranking.summarize(data)
    data = controls()
    data["policies"]["expanded"]["entries"][0]["samples_us"] = []
    with pytest.raises(ValueError, match="unmeasured"):
        ranking.summarize(data)
    data = controls()
    data["replay"][0]["rounds"].pop()
    with pytest.raises(ValueError, match="five complete"):
        ranking.summarize(data)
