"""Executable facts for the fixed segment experiments."""
from copy import deepcopy

import pytest

from intentbench.harness.devices.cubin import instruction_sites
from intentbench.implementations.segment_work import segment_sites
from intentbench.studies.mechanisms import BLOCK, segment_factorials, segment_work, crossed_effects
from intentbench.studies.revision import statistics


def test_static_sites_are_scoped_to_the_selected_symbol():
    sass = """Function : entry2
 /*10*/ UTMALDG.4D [x] ;
 /*20*/ EXIT ;
 Function : entry
 /*00*/ @!P0 HGMMA.64x128x16.F32 R1, R2 ;
 /*20*/ @UP1 UTMALDG.4D [UR1] ;
 /*30*/ @P0 UTMALDG.4D [UR2] ;
 /*50*/ EXIT ;
"""
    sites = instruction_sites(sass, "entry")
    assert sites["UTMALDG"] == 2 and sites["HGMMA"] == 1 and sites["LDL"] == 0
    assert not instruction_sites(sass, "unknown")
    assert not instruction_sites(sass + sass, "entry")
    assert not instruction_sites(sass.rsplit("EXIT", 1)[0], "entry")


def example():
    return dict(grid=[32, 1, 1], abi=[dict(dtype="f16")] * 4, entry="kernel", source="""
def kernel(q,k,v,o):
    x = ct.astype(ct.bid(0),ct.int64)
    upper = ct.astype(x & 7,ct.int32)
    a = ct.load(q,allow_tma=True)
    for i in range(0,upper,1):
        b = ct.load(k,latency=4,allow_tma=True)
        c = ct.mma(a,ct.transpose(b),zero)
        d = ct.load(v,latency=4,allow_tma=True)
        out = ct.mma(c,d,out)
    b = ct.load(k,allow_tma=True)
    c = ct.mma(a,ct.transpose(b),zero)
    d = ct.load(v,allow_tma=True)
    out = ct.mma(c,d,out)
    ct.store(o,out)
""")


def test_counted_prefix_and_peeled_diagonal_come_from_the_grid():
    data = example()
    assert segment_sites(data) == dict(blocks=32, trips=[4]*8, guarded=False, diagonal=True,
                                       transfer="tile-permit", latency=4, columns=1)
    data["source"] = data["source"].replace("x & 7", "x % 4")
    assert segment_sites(data)["trips"] == [8]*4


@pytest.mark.parametrize("source,replacement", [
    ("latency=4", "latency=1"), ("allow_tma=True", "allow_tma=False"),
    ("ct.load", "ct.gather"), ("x & 7", "opaque(x)"), ("range(0,upper,1)", "stream()"),
    ("ct.mma(c,d,out)", "ct.mma(c,d)"), ("ct.store(o,out)", "pass")])
def test_ambiguous_or_collapsed_interventions_do_not_yield_work(source, replacement):
    data = example()
    data["source"] = data["source"].replace(source, replacement, 1)
    with pytest.raises(ValueError):
        segment_sites(data)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_split_panels_preserve_bytes_and_product_flops(target):
    trial = next(t for t in segment_factorials(statistics())
                 if t.name == "causal-columns" and t.tier == "large" and t.target == target)
    assert trial.options["record_segment_work"]
    rows = []
    for idx, (label, cfg) in enumerate(trial.configurations.items()):
        pruned = idx >= 2
        identity = dict(structures={BLOCK+"segment-partition": "128x128"}, native=cfg["native"])
        code = dict(blocks=4096, guarded=False, diagonal=pruned, columns=1 + idx % 2,
                    trips=[128]*32 if pruned else [0]*32+[4096],
                    latency=4 if target == "cutile" else None,
                    transfer="tile-permit" if target == "cutile" else "device")
        selection = dict(runtime_identity=identity, segment_sites=code)
        rows.append(dict(implementation=label, status="passed", correctness="passed", speedup=1.,
                         metadata=dict(author_program="online_attention", selection=selection)))
    a, b, c, d = segment_work(trial, rows[::-1])
    assert a["score_products"] == 131072 and c["score_products"] == 67584
    assert a["value_products"] * 2 == b["value_products"]
    assert c["value_products"] * 2 == d["value_products"]
    assert a["matrix_flops"] == b["matrix_flops"] == 2**40
    assert c["kv_operand_bytes"] == d["kv_operand_bytes"] == 4429185024
    assert a["valid_elements"] == d["valid_elements"]
    for key, value in (("columns", 1), ("guarded", True), ("trips", [4096]), ("diagonal", False)):
        bad = deepcopy(rows)
        bad[3]["metadata"]["selection"]["segment_sites"][key] = value
        with pytest.raises(ValueError):
            segment_work(trial, bad)
        assert crossed_effects(trial, bad) is None
