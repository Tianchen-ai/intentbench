from copy import deepcopy
from types import SimpleNamespace

import pytest

from intentbench.studies.mechanisms import indexed_chain_factorial, projection_packing_factorials
from intentbench.studies.projections import projection_selection, projection_work


def row(label, plan, **kwargs):
    selection = dict(product_plan=plan, prepared_product=label.endswith("-prepared"), **kwargs)
    return dict(implementation=label, metadata=dict(selection=selection))


def projected(sliced):
    trial = next(t for t in projection_packing_factorials() if t.name == (
        "mla_head_query_projection" if sliced else "quantized_gemm"))
    tile = [64, 512, 128] if sliced else [128, 128, 128]
    extent = [512, 512, 128, 1] if sliced else [4096, 14336, 4096, 1]
    rows = []
    for label in trial.configurations:
        share = (8 if sliced else 2) if "@shared" in label else 1
        local = [int(not sliced)] if label.endswith("-prepared") else [8, 2, 16]
        plan = dict(extent=extent, layout="sliced" if sliced else "projected", tile=tile,
                    owners=8 if sliced else 4096, reuse=share, invariant_rhs=False,
                    sites=[tile+local] * (1 if sliced else share))
        rows.append(row(label, plan))
    return trial, rows


@pytest.mark.parametrize("sliced", [False, True])
def test_projection_work_requires_equal_arithmetic_and_real_rhs_reuse(sliced):
    trial, rows = projected(sliced)
    a, b, c, d = projection_work(trial, rows)
    assert a["right_pack_bytes"] == b["right_pack_bytes"] == c["right_pack_bytes"] * (8 if sliced else 2)
    assert len({x["scalar_products"] for x in (a, b, c, d)}) == 1
    assert a["scalar_products"] == (8*512*512*128 if sliced else 4096*14336*4096)
    assert a["left_pack_bytes"] == d["left_pack_bytes"]
    for change in (dict(reuse=1), dict(sites=[]), dict(invariant_rhs=True),
                   dict(sites=[rows[-1]["metadata"]["selection"]["product_plan"]["tile"] + [int(sliced)]])):
        wrong = deepcopy(rows)
        wrong[-1]["metadata"]["selection"]["product_plan"].update(change)
        with pytest.raises(ValueError):
            projection_work(trial, wrong)
    rows[0]["metadata"]["selection"]["prepared_product"] = True
    with pytest.raises(ValueError, match="local product"):
        projection_work(trial, rows)


def test_indexed_row_padding_clips_signed_offsets_and_counts_both_products():
    trial = indexed_chain_factorial()
    rows = []
    for label in trial.configurations:
        direct = "@panels" in label
        m = 64 if direct else 32
        local = [1] if label.endswith("-prepared") else [8, 2, 16]
        plan = dict(layout="indexed-columns" if direct else "indexed-rows", owners=4,
                    extent=[100, 256, 256, 512, 1], tile=[m, 128, 128, 128],
                    sites=[[m,128,128,*local]] * 2, invariant_rhs=False, reuse=1)
        rows.append(row(label, plan, route_offsets=[-101, 33, 33, -2, 107]))
    a, b, c, d = projection_work(trial, rows)
    assert a["live_rows"] == d["live_rows"] == 100
    assert a["issued_rows"] == 6*32 and c["issued_rows"] == 4*64
    assert b["state_copy_bytes"] == 2*6*4*2*32*128*4 and not d["state_copy_bytes"]
    assert c["scalar_products"] == 4*64*512*(256+256)
    assert a["panel_calls"] == 6*4*(2+2)
    # Matching both inline arms to each other is insufficient when
    # neither arm honored the requested register geometry.
    wrong = deepcopy(rows)
    for arm in (wrong[0], wrong[2]):
        for site in arm["metadata"]["selection"]["product_plan"]["sites"]:
            site[3:] = [4, 4, 16]
    with pytest.raises(ValueError, match="requested register shape"):
        projection_work(trial, wrong)
    rows[1]["metadata"]["selection"]["route_offsets"][1] = 32
    with pytest.raises(ValueError, match="inputs"):
        projection_work(trial, rows)


def test_inspection_never_recompiles_an_ambiguous_arm():
    with pytest.raises(ValueError, match="single executed"):
        projection_selection(SimpleNamespace(_fast_table={}), ())
    _, rows = projected(True)
    plan = rows[1]["metadata"]["selection"]
    data = dict(source="no prepared call", onednn=True)
    call = SimpleNamespace(tuning_report=lambda: plan, artifact=SimpleNamespace(data=data))
    kernel = SimpleNamespace(_fast_table={0: SimpleNamespace(call=call)})
    with pytest.raises(ValueError, match="host plan"):
        projection_selection(kernel, ())
