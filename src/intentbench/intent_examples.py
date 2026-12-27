"""Load IntentDSL author programs from a selected checkout or installed package."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from .checkout import example_source

_CACHE: dict[Path, ModuleType] = {}


def resolve_intent_root(env: Any = None) -> Path:
    """Resolve the root containing `examples/<domain>/` for the selected compiler."""
    selected = getattr(env, "intent_root", None) or os.environ.get("INTENT_ROOT", "").strip()
    if selected:
        candidates = [Path(selected)]
    else:
        import intentdsl
        package = Path(intentdsl.__file__).resolve().parent
        candidates = [package]
        if package.parent.name == "python":
            candidates.append(package.parents[1])
    for cand in candidates:
        root = example_source(cand)
        if root is not None:
            return root
    raise FileNotFoundError(
        "IntentDSL examples missing. Select a root containing examples/ with --intent-root."
    )


def load_intent_examples(env: Any = None) -> ModuleType:
    """Import `examples` package from the resolved Intent checkout."""
    root = resolve_intent_root(env)
    cached = _CACHE.get(root)
    if cached is not None:
        return cached
    examples_dir = root / "examples"
    init_py = examples_dir / "__init__.py"
    digest = hashlib.sha1(str(examples_dir).encode("utf-8")).hexdigest()[:12]
    pkg_name = f"_intentdsl_examples_{digest}"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        init_py,
        submodule_search_locations=[str(examples_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Intent examples package from {init_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    _CACHE[root] = module
    return module
