"""Zero-SDK product exit discovery and device-kind resolution."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping


@dataclass(frozen=True)
class ExitSpec:
    name: str
    device_kind: str
    at: str = ""
    description: str = ""
    valid: bool = True


def parse_exits_mapping(raw: Any, *, origin: str = "layout") -> dict[str, ExitSpec]:
    entries: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, Mapping):
                entries[str(k)] = v
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and "name" in item:
                entries[str(item["name"])] = item
    result: dict[str, ExitSpec] = {}
    for name, item in entries.items():
        device_kind = str(item.get("device_kind") or "").strip()
        if not device_kind:
            raise ValueError(f"exit {name!r} in {origin} does not declare device_kind")
        result[name] = ExitSpec(
            name=name,
            device_kind=device_kind,
            at=str(item.get("at") or ""),
            description=str(item.get("description") or ""),
            valid=bool(item.get("valid", True)),
        )
    return result


def discover_product_exits(
    package_name: str,
    *,
    library: str | Path | None = None,
    library_env: str | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> dict[str, ExitSpec]:
    """Obtain execution targets from the public compiler API, without loading a device."""
    import importlib
    intentdsl = importlib.import_module("intentdsl")

    explicit = library or (os.environ.get(library_env) if library_env else None)
    exits = intentdsl.exits(library=explicit, configuration=configuration)
    return parse_exits_mapping(exits, origin=package_name)


def resolve_device_for_kind(
    requested_device: str,
    device_kind: str,
    *,
    label: str = "",
) -> tuple[str, str | None]:
    """Resolve 'auto' or validate an explicit device string against a declared device_kind."""
    owner = label or device_kind
    if device_kind == "cpu":
        device = "cpu" if requested_device == "auto" else requested_device
        if device != "cpu":
            return device, f"{owner} requires a CPU execution environment"
        return device, None
    device = f"{device_kind}:0" if requested_device == "auto" else requested_device
    if device != device_kind and not device.startswith(device_kind + ":"):
        return device, f"{owner} requires a {device_kind.upper()} execution environment"
    return device, None
