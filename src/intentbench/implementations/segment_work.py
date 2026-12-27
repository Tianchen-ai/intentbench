"""Recover work at the issued tile-program boundary, outside timed calls.

The supported experiment has a single counted loop, optionally guarded and
followed by one peeled diagonal. Evaluate only its integer index slice. Do
not execute source or infer loop trip counts from the requested switches.
"""
import ast
import operator

import numpy as np


_OP = {ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
       ast.Mult: operator.mul, ast.Add: operator.add, ast.BitAnd: operator.and_,
       ast.RShift: operator.rshift, ast.Lt: operator.lt}


def _name(n):
    return ast.unparse(n.func) if isinstance(n, ast.Call) else ""


def _counts(tree, blocks):
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)]
    if (len(loops) != 1 or len(guards) > 1 or
            any(isinstance(n, (ast.While, ast.Break, ast.Continue, ast.Return)) for n in ast.walk(tree))):
        raise ValueError("expected one counted segment loop")
    loop, = loops
    if (loop.orelse or _name(loop.iter) != "range" or len(loop.iter.args) != 3 or
            (guards and loop not in guards[0].body) or (not guards and loop not in tree.body)):
        raise ValueError("unrecognized segment bound")
    defs = {stmt.targets[0].id: stmt.value for stmt in tree.body
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
            and stmt.lineno < loop.lineno}

    def index(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.Name) and n.id in defs:
            return index(defs[n.id])
        if _name(n) in ("tl.program_id", "ct.bid") and ast.literal_eval(n.args[0]) == 0:
            return np.arange(blocks, dtype=np.int64)
        if _name(n) in ("tl.cast", "ct.astype"):
            return index(n.args[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "to":
            return index(n.func.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OP:
            return _OP[type(n.op)](index(n.left), index(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Lt):
            return index(n.left) < index(n.comparators[0])
        raise ValueError("unsupported segment index expression")

    start, end, step = map(index, loop.iter.args)
    if start != 0 or step not in (1, 128):
        raise ValueError("unexpected segment step")
    trips = np.broadcast_to((end + step - 1) // step, (blocks,))
    if np.any(trips < 0) or (guards and not np.array_equal(index(guards[0].test), trips > 0)):
        raise ValueError("guard does not preserve the counted segment loop")
    return loop, bool(guards), np.bincount(trips).tolist()


def segment_sites(data):
    """Summarize the exact emitted entry, including the launch grid and its work histogram."""
    grid = data["grid"]
    if (list(grid[1:]) != [1, 1] or grid[0] <= 0 or
            [a["dtype"] for a in data["abi"][:4]] != ["f16"] * 4):
        raise ValueError("unsupported segment grid or element type")
    tree, = [n for n in ast.parse(data["source"]).body
             if isinstance(n, ast.FunctionDef) and n.name == data["entry"]]
    loop, guarded, trips = _counts(tree, grid[0])
    body = set(ast.walk(loop))
    all_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    if any(_name(n) in ("ct.gather", "ct.scatter") for n in all_calls):
        raise ValueError("indexed I/O in a contiguous segment experiment")
    loads = [n for n in all_calls if _name(n).endswith(".load")]
    stores = [n for n in all_calls if _name(n).endswith(".store")]
    issues = [n for n in all_calls if _name(n) in ("ct.mma", "tl.dot")]
    if len(stores) != 1 or stores[0] in body or not issues:
        raise ValueError("expected one segment publication")
    cutile = _name(issues[0]) == "ct.mma"

    def option(n, k):
        return next((ast.literal_eval(arg.value) for arg in n.keywords if arg.arg == k), None)

    if cutile:
        flags = {option(n, "allow_tma") for n in loads}
        latencies = {option(n, "latency") for n in loads if n in body}
        if flags not in ({True}, {False}) or len(latencies) != 1:
            raise ValueError("mixed segment transfer or latency hints")
        transfer = "tile-permit" if flags == {True} else "tile-forbid"
        latency, = latencies
    else:
        host = len(data.get("host_descriptors") or [])
        device = sum(_name(n) == "tl.make_tensor_descriptor" for n in all_calls)
        transfer = {(4, 0): "host", (0, 4): "device", (0, 0): "pointer"}.get((host, device))
        if not transfer or any((_name(n) in ("tl.load", "tl.store")) != (transfer == "pointer")
                               for n in loads + stores):
            raise ValueError("inconsistent descriptor binding")
        latency = None

    def products(inside):
        calls = [n for n in issues if (n in body) == inside]
        qk = [n for n in calls if _name(n.args[1]) in ("ct.transpose", "tl.trans")]
        pv = [n for n in calls if n not in qk]
        if not inside and not calls:
            return 0
        if len(qk) != 1 or len(pv) not in (1, 2) or any(len(n.args) != 3 for n in pv):
            raise ValueError("expected one score and one or two accumulating value products")
        return len(pv)

    columns, diagonal = products(True), products(False)
    if (diagonal not in (0, columns) or sum(n in body for n in loads) != 2 or
            len(loads) != (5 if diagonal else 3)):
        raise ValueError("unexpected peeled products or input multiplicity")
    return dict(blocks=grid[0], trips=trips, guarded=guarded, diagonal=bool(diagonal),
                transfer=transfer, latency=latency, columns=columns)
