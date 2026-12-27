"""Physical work of CPU panel products. Count logical transfers, independent of cache hits."""


def projection_selection(kernel, inputs):
    """Inspect the executed host binding after the call. Never bind a substitute."""
    entries = tuple(kernel._fast_table.values())
    if len(entries) != 1:
        raise ValueError("expected a single executed panel binding")
    call = entries[0].call
    report = call.tuning_report()
    plan = report.get("product_plan")
    if not plan:
        raise ValueError("the host entry has no realized product sites")
    artifact = call.artifact.data
    prepared = "intent_brgemm_tile" in artifact["source"]
    if prepared != artifact["onednn"]:
        raise ValueError("host plan disagrees with the emitted panel product")
    report["prepared_product"] = prepared
    if plan["layout"].startswith("indexed-"):
        *_, slot = plan["extent"]
        cuts = inputs[slot]
        if cuts.ndim != 1 or cuts.numel() != plan["owners"] + 1:
            raise ValueError("invalid projection offsets")
        report["route_offsets"] = cuts.tolist()
    return report


def _dims(seq, size):
    if not isinstance(seq, list) or len(seq) != size or any(type(x) is not int or x <= 0 for x in seq):
        raise ValueError("invalid panel geometry")
    return seq


def _tiles(live, width):
    if live % width:
        raise ValueError("unexpected incomplete projection panel")
    return live // width


def _work(selected, settings):
    p = selected.get("product_plan") or {}
    prepared = settings["panel_brgemm"]
    if selected.get("prepared_product") is not prepared:
        raise ValueError("local product differs from requested arm")
    owners, reuse = _dims([p.get("owners"), p.get("reuse")], 2)
    layout = p.get("layout")
    if p.get("invariant_rhs") is not False:
        raise ValueError("unaccounted invariant packing")
    moves = 0
    if "pack_projections" in settings:
        columns = settings["pack_projections"]
        if layout != ("indexed-columns" if columns else "indexed-rows") or reuse != 1:
            raise ValueError("unexpected indexed state layout")
        extent = p.get("extent")
        if not isinstance(extent, list) or len(extent) != 5 or type(extent[4]) is not int or extent[4] < 0:
            raise ValueError("invalid offset slot")
        rows, n, k, hidden = _dims(extent[:4], 4)
        mr, nr, kr, hr = _dims(p.get("tile"), 4)
        cuts = selected.get("route_offsets")
        if (not isinstance(cuts, list) or len(cuts) != owners + 1 or
                any(type(x) is not int for x in cuts)):
            raise ValueError("missing indexed panel bounds")
        # Match the signed slice normalization of the generated owner.
        cuts = [max(0, min(rows, x + rows if x < 0 else x)) for x in cuts]
        lengths = [max(0, b - a) for a, b in zip(cuts, cuts[1:])]
        live = sum(lengths)
        batches = sum((length + mr - 1) // mr for length in lengths)
        latent = _tiles(hidden, hr)
        first = batches * latent * _tiles(k, kr)
        second = batches * latent * _tiles(n, nr)
        # In the row-major version, copy each state block both ways.
        if not columns:
            moves = 2 * second * mr * nr * 4
        operands = [(mr, hr, kr), (mr, nr, hr)]
        calls = first + second
        left = first * mr * kr
        right = first * kr * hr + second * hr * nr
        padded = batches * mr
        products = padded * hidden * (k + n)
    else:
        if layout not in ("projected", "sliced") or (reuse > 1) != settings["reuse_projection_rhs"]:
            raise ValueError("right-panel sharing differs from requested arm")
        m, n, k, blocks = _dims(p.get("extent"), 4)
        mr, nr, kr = _dims(p.get("tile"), 3)
        slices = owners if layout == "sliced" else 1
        if (layout == "projected" and owners != m) or (layout == "sliced" and blocks != 1):
            raise ValueError("invalid product owner extent")
        live = padded = slices * m
        batches = slices * _tiles(m, mr)
        _tiles(m, mr * reuse)
        calls = batches * _tiles(n, nr) * _tiles(k, kr) * blocks
        operands = [(mr, nr, kr)] * (reuse if layout == "projected" else 1)
        left = calls * mr * kr
        right = _tiles(calls, reuse) * kr * nr
        products = calls * mr * nr * kr

    sites = p.get("sites")
    if not isinstance(sites, list) or len(sites) != len(operands):
        raise ValueError("missing or duplicated product site")
    for site, operand in zip(sites, operands, strict=True):
        if prepared:
            if site != [*operand, int(layout != "sliced")]:
                raise ValueError("prepared panel dimensions or accumulation disagree")
        else:
            m, n, k, r, packets, lanes = _dims(site, 6)
            if ("panel_register_shape" in settings and
                    settings["panel_register_shape"] != [r, packets]):
                raise ValueError("local product differs from requested register shape")
            if (m, n, k) != operand or m % r or n % (packets * lanes):
                raise ValueError("incorrect register panel coverage")
    return dict(layout=layout, owners=owners, live_rows=live, issued_rows=padded,
                row_panels=batches, rhs_reuse=reuse, panel_calls=calls,
                left_pack_bytes=left * 4, right_pack_bytes=right * 4,
                state_copy_bytes=moves, scalar_products=products,
                local_product="prepared" if prepared else "inline",
                product_sites="|".join("x".join(map(str, site)) for site in sites))


def projection_work(trial, rows):
    """Require matching geometry and input population across each controlled pair."""
    arms = {row["implementation"]: row["metadata"].get("selection") or {} for row in rows}
    if len(rows) != 4 or set(arms) != set(trial.configurations):
        raise ValueError("incomplete projection comparison")
    work, layouts, inputs, locals_ = [], {}, [], {}
    for label, config in trial.configurations.items():
        settings = config["exits"]["mojo"]["options"]
        selected = arms[label]
        item = _work(selected, settings)
        plan = selected["product_plan"]
        outer = label.partition("@")[2].split("-")[0]
        geometry = {k: v for k, v in plan.items() if k != "sites"}
        if layouts.setdefault(outer, geometry) != geometry:
            raise ValueError("local substitution changed panel geometry")
        inputs.append((plan["extent"], plan["owners"], selected.get("route_offsets")))
        # Outer grouping can change the local operand shapes. Keep the
        # inner arithmetic and register blocking fixed across outer arms.
        kind = item["local_product"]
        kernels = {tuple(site[3:]) for site in plan["sites"]}
        if locals_.setdefault(kind, kernels) != kernels:
            raise ValueError("outer change also changed the local product")
        work.append(dict(implementation=label, **item))
    if len(layouts) != 2 or len(locals_) != 2 or any(x != inputs[0] for x in inputs):
        raise ValueError("different projection inputs or missing intervention")
    return work
