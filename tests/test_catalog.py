import csv
from pathlib import Path
import subprocess
import sys


def test_every_scoreboard_workload_is_registered():
    from intentbench.registry import workloads
    from intentbench.scoreboard import default_scoreboard_csv_path

    reg = workloads()
    csv_path = default_scoreboard_csv_path()
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8", newline="") as f:
        scoreboard_workloads = {row["workload"] for row in csv.DictReader(f)}
    missing = scoreboard_workloads - set(reg.keys())
    assert not missing, f"Unregistered scoreboard workloads: {sorted(missing)}"
    # Every registered workload comes from workloads/<domain>.py (no catalog.json / corpus_adapter).
    for name, decl in reg.items():
        assert "corpus_adapter" not in decl.factory and "side_workload" not in decl.factory, name


def test_scoreboard_preserves_device_and_avoids_inventing_failure_reasons(tmp_path):
    from intentbench import scoreboard as board
    table = tmp_path / "comparison.csv"
    table.write_text(
        "device,exit,classification\nH100,triton,tie\n5090d,triton,slower\n"
        "K1,rvv,faster\nK1,rvv,unpaired\n", encoding="utf-8"
    )
    summary = board.summarize_scoreboard_csv(table)
    assert summary["paired_calls"] == 3 and summary["total_calls"] == 4
    report = board.render_readme_scoreboard_summary(summary)
    assert "| Triton | H100 | 0 | 1 | 0 | 0 |" in report
    assert "| Triton | RTX 5090 D | 0 | 0 | 1 | 0 |" in report
    assert "| RVV C | K1 | 1 | 0 | 0 | 1 |" in report
    assert "Xeon" not in report and "MLU370" not in report
    assert "five-exit" not in board.render_inline_scoreboard_summary(summary)


def test_offline_scoreboard_links_are_relative_to_each_document(tmp_path):
    from intentbench import scoreboard as board
    table = tmp_path / board.DEFAULT_CSV_URL
    table.parent.mkdir(parents=True)
    table.write_bytes(board.default_scoreboard_csv_path().read_bytes())
    pages = [tmp_path / "README.md", tmp_path / "doc" / "scoreboard.en.md"]
    pages[1].parent.mkdir()
    for page in pages:
        page.write_text(board.SCOREBOARD_README_START + board.SCOREBOARD_README_END)
    board.sync_readme_scoreboard_blocks(table, pages)
    assert f"({board.DEFAULT_CSV_URL})" in pages[0].read_text()
    assert f"(../{board.DEFAULT_CSV_URL})" in pages[1].read_text()
    assert f"(../{board.DEFAULT_UNPAIRED_CSV_URL})" in pages[1].read_text()
    board.sync_readme_scoreboard_blocks(table, pages, csv_link="measurements.csv")
    assert all("(measurements.csv)" in page.read_text() for page in pages)


def test_scoreboard_resolves_target_and_prefix_installs(tmp_path, monkeypatch):
    from importlib import metadata
    from intentbench import scoreboard

    relative = Path("share/intentbench/results/v0.6/v0.6-semantics.csv")
    for directory in (tmp_path / "target", tmp_path / "user"):
        csv_path = directory / relative
        csv_path.parent.mkdir(parents=True)
        csv_path.touch()
        packages = directory if directory.name == "target" else directory / "lib" / "site-packages"
        packages.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(scoreboard, "__file__", str(packages / "intentbench" / "scoreboard.py"))
        item = metadata.PackagePath("../../" + relative.as_posix())
        item.dist = metadata.PathDistribution(packages / "intentbench-1.0.0.dist-info")
        monkeypatch.setattr(metadata, "distribution", lambda _name: type("Archive", (), {"files": [item]}))
        assert scoreboard.default_scoreboard_csv_path() == csv_path


def test_discovery_does_not_import_optional_sdks():
    script = """
import ast, pathlib, sys
import intentbench.harness
import intentbench
from intentbench.cli import main
main(['list', '--json'])
assert not set(('intent','intentdsl','torch','triton','cuda')) & sys.modules.keys()

# Skeleton package must have zero product imports; suite must not import compiler internals.
skeleton_root = pathlib.Path(intentbench.harness.__file__).resolve().parent
for path in skeleton_root.rglob('*.py'):
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(('intent', 'intentdsl', 'intentbench')), f'{path}: forbidden {mod}'

forbidden_prefixes = (
    'intent.', 'intentdsl.levels', 'intentdsl.exits', 'intentdsl.runtime', 'intentdsl.compiler',
)
suite_root = pathlib.Path(intentbench.__file__).resolve().parent
for path in suite_root.rglob('*.py'):
    if 'references' in path.parts:
        continue
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(forbidden_prefixes), f'{path}: forbidden private import {mod}'
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
