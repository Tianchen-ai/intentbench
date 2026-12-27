"""Resolve the compiler and examples from one explicit source distribution."""
from pathlib import Path


def python_source(root):
    root = Path(root).expanduser().resolve()
    # The standalone project keeps python/ next to examples/. A combined
    # distribution places the native build and Python sources in compiler/.
    for folder in (root / "python", root / "compiler" / "python"):
        if (folder / "intentdsl" / "__init__.py").is_file():
            return folder
    return None


def example_source(root):
    root = Path(root).expanduser().resolve()
    if (root / "examples" / "__init__.py").is_file():
        return root
    if root.name == "compiler" and python_source(root) and (
        root.parent / "examples" / "__init__.py"
    ).is_file():
        return root.parent
    return None
