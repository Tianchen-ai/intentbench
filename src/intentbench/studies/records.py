"""Work of the two-step RVV record experiments, including input preparation."""
import re


def _body(step):
    data = step.artifact.data
    head = data["native_symbol"] + "("
    if data["backend"] != "rvv" or data["source"].count(head) != 1:
        raise ValueError("missing unique RVV worker entry")
    return data["source"].split(head)[1]


def record_sites(call):
    """Ignore helper definitions. Observe both worker bodies and the bound allocation."""
    if len(call.steps) != 2:
        raise ValueError("expected exactly one activation preparation and one projection")
    prepare, project = call.steps
    x, packed = prepare.bound.owners
    weights, active, out = project.bound.owners
    m, n = map(int, out.shape)
    groups = int(weights.shape[1])
    if (min(m, n, groups) <= 0 or tuple(x.shape) != (m, groups, 256) or
            tuple(weights.shape) != (n, groups, 144) or tuple(active.shape) != (m, groups, 292) or
            tuple(packed.shape) != tuple(active.shape) or
            any(not a.flags.c_contiguous for a in (x, weights, active, out, packed)) or
            [str(a.dtype) for a in (x, weights, active, out, packed)] !=
            ["float32", "uint8", "uint8", "float32", "uint8"] or
            packed.ctypes.data != active.ctypes.data):
        raise ValueError("projection changed the packed activation layout")
    encode, worker = map(_body, call.steps)
    sites = re.findall(r"\bintent_dot_q4_q8(_short|_tile)?\(", worker)
    if encode.count("intent_pack_q8(") != 1 or not sites or len(set(sites)) != 1:
        raise ValueError("missing or mixed RVV record implementations")
    if sites[0] == "_short" and (weights.ctypes.data | active.ctypes.data) & 3:
        raise ValueError("unaligned record would take the scalar repair")
    return dict(rows=m, columns=n, groups=groups, sites=len(sites),
                product={"": "plain", "_short": "partials", "_tile": "quartet"}[sites[0]])


def record_work(trial, rows):
    """Count issued invocations and operand references before native load elimination."""
    m = {"rows/q4_k_decode": 1, "rows/q4_k_prefill": 128}[trial.workload]
    n, depth = trial.parameters["n"], trial.parameters["k"]
    groups = depth // 256
    members = {r["implementation"]: r["metadata"] for r in rows}
    if (depth % 256 or n % 4 or len(rows) != 4 or set(members) != set(trial.configurations)):
        raise ValueError("incomplete packed product comparison")
    work = []
    for label, config in trial.configurations.items():
        meta = members[label]
        selected = meta.get("selection") or {}
        steps = selected.get("steps", [])
        if (meta.get("author_program") != "project_rows" or
                meta.get("timing_boundary") != "activation_quantization_and_projection" or
                [step.get("kernel") for step in steps] != ["encode_rows", "record_product"]):
            raise ValueError("missing complete projection including activation quantization")
        opts = config["exits"]["rvv"]["options"]
        width = opts["record_group"]
        product = "partials" if opts["record_tiles"] else "plain"
        schedule = steps[1].get("runtime_identity", {}).get("structures", {})
        choice = schedule.get("levels/execution/cpu::ordered-owners", "")
        match = re.fullmatch(r"grain-(\d+)" if width == 1 else rf"shared-(\d+)x{width}", choice)
        facts = selected.get("record_sites")
        if not match or facts != dict(rows=m, columns=n, groups=groups, sites=width, product=product):
            raise ValueError(f"realized owner or record product differs from {label}")
        products = m * n * groups
        # Plain reads the same 32-byte nibble pair once per half. The
        # short tree reuses one load for both halves. Both still consume
        # one Q8 record per dot, even for a four-column outer schedule.
        work.append(dict(implementation=label, rows=m, columns=n, depth=depth,
                         owner_width=width, owner_grain=int(match[1]), owners=m*n//width,
                         local_product=product, sites_per_group=facts["sites"],
                         encoded_records=m*groups, activation_write_bytes=m*groups*292,
                         record_products=products, integer_products=products*256,
                         activation_payload_bytes=products*256,
                         weight_payload_bytes=products*(128 if product == "partials" else 256),
                         output_bytes=m*n*4))
    return work
