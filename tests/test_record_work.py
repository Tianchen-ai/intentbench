from types import SimpleNamespace as Struct

import numpy as np
import pytest

from intentbench.studies.records import record_sites, record_work
from intentbench.studies.revision import partial_products


def invocation(m=1, n=512, groups=2, width=1, name=""):
    def step(owners, body):
        source = "void intent_dot_q4_q8_tile() {}\nvoid owner_task_instance() {" + body + "}"
        data = dict(backend="rvv", native_symbol="owner_task_instance", source=source)
        return Struct(artifact=Struct(data=data), bound=Struct(owners=owners))
    x = np.zeros((m, groups, 256), np.float32)
    q8 = np.zeros((m, groups, 292), np.uint8)
    w = np.zeros((n, groups, 144), np.uint8)
    out = np.zeros((m, n), np.float32)
    return Struct(steps=(step([x, q8], "intent_pack_q8();"),
                         step([w, q8, out], f"intent_dot_q4_q8{name}();" * width)))


def test_records_need_the_same_preparation_and_a_real_aligned_product():
    call = invocation(width=4, name="_short")
    assert record_sites(call) == dict(rows=1, columns=512, groups=2, sites=4, product="partials")
    p = call.steps[1].bound.owners
    p[1] = p[1].copy()
    with pytest.raises(ValueError, match="activation layout"):
        record_sites(call)
    p[1] = call.steps[0].bound.owners[1]
    p[0] = np.empty(p[0].size + 1, np.uint8)[1:].reshape(p[0].shape)
    with pytest.raises(ValueError, match="unaligned"):
        record_sites(call)
    call = invocation()
    call.steps[0].artifact.data["source"] = "void owner_task_instance() {}"
    with pytest.raises(ValueError, match="mixed"):
        record_sites(call)


@pytest.mark.parametrize("prefill", [False, True])
def test_column_groups_and_local_products_change_different_counts(prefill):
    t = next(t for t in partial_products() if t.tier == "small" and ("prefill" in t.name) == prefill)
    rows = []
    for i, label in enumerate(t.configurations):
        width = 4 if i >= 2 else 1
        product = "_short" if i % 2 else ""
        facts = record_sites(invocation(m=128 if prefill else 1, width=width, name=product))
        plan = {"levels/execution/cpu::ordered-owners": "shared-256x4" if width == 4 else "grain-256"}
        steps = [dict(kernel="encode_rows"),
                 dict(kernel="record_product", runtime_identity=dict(structures=plan))]
        meta = dict(author_program="project_rows", timing_boundary="activation_quantization_and_projection",
                    selection=dict(steps=steps, record_sites=facts))
        rows.append(dict(implementation=label, metadata=meta))
    a, b, c, d = record_work(t, rows)
    assert a["owners"] == b["owners"] == 4*c["owners"] == 4*d["owners"]
    assert a["weight_payload_bytes"] == 2*b["weight_payload_bytes"] == 2*d["weight_payload_bytes"]
    assert a["integer_products"] == d["integer_products"] == (128 if prefill else 1)*512**2
    assert a["encoded_records"] == d["encoded_records"] == (256 if prefill else 2)
    rows[-1]["metadata"]["selection"]["record_sites"]["product"] = "quartet"
    with pytest.raises(ValueError, match="realized owner"):
        record_work(t, rows)
