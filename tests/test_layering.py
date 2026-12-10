"""Static enforcement of the layering rules: pokerlab/ <- services <- app/."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def imported_modules(source: str) -> Iterator[str]:
    """Yield the dotted name of everything imported anywhere in ``source``.

    ``from a import b`` yields ``a.b``. Relative imports are yielded with leading dots.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            yield from (f"{prefix}.{alias.name}" for alias in node.names)


def within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def app_violation(module: str) -> bool:
    return within(module, "pokerlab") and not within(module, "pokerlab.services")


def python_files(folder: str) -> list[Path]:
    return sorted((ROOT / folder).rglob("*.py"))


@pytest.mark.parametrize("path", python_files("pokerlab"), ids=str)
def test_package_never_imports_streamlit(path: Path) -> None:
    bad = [m for m in imported_modules(path.read_text()) if within(m, "streamlit")]
    assert not bad


@pytest.mark.parametrize("path", python_files("app"), ids=str)
def test_app_imports_only_services(path: Path) -> None:
    bad = [m for m in imported_modules(path.read_text()) if app_violation(m)]
    assert not bad


@pytest.mark.parametrize(
    ("source", "violates"),
    [
        ("import pokerlab.core", True),
        ("from pokerlab import core", True),
        ("from pokerlab.experiments.plotting_style import ACCENT", True),
        ("def f() -> None:\n    import pokerlab", True),
        ("from pokerlab import services", False),
        ("from pokerlab.services import register_template", False),
        ("import pokerlab_other", False),
    ],
)
def test_layering_rule_detects_violations(source: str, violates: bool) -> None:
    assert any(app_violation(m) for m in imported_modules(source)) is violates
