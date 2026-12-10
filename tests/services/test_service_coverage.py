"""Every function a service exports is called by some service test."""

import ast
import importlib
import inspect
import pkgutil
from pathlib import Path

import pokerlab.services

TESTS = Path(__file__).resolve().parent


def called_functions() -> set[tuple[str, str]]:
    """(service module, function) pairs called in the service tests, import names resolved."""
    pairs = set()
    for path in TESTS.glob("test_*.py"):
        tree = ast.parse(path.read_text())
        modules: dict[str, str] = {}
        functions: dict[str, tuple[str, str]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == "pokerlab.services":
                    modules[local] = alias.name
                elif node.module.startswith("pokerlab.services."):
                    functions[local] = (node.module.rsplit(".", 1)[1], alias.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if isinstance(target, ast.Name) and target.id in functions:
                pairs.add(functions[target.id])
            elif (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id in modules
            ):
                pairs.add((modules[target.value.id], target.attr))
    return pairs


def exported() -> list[tuple[str, str]]:
    out = []
    for info in pkgutil.iter_modules(pokerlab.services.__path__):
        module = importlib.import_module(f"pokerlab.services.{info.name}")
        for name in getattr(module, "__all__", ()):
            if inspect.isfunction(getattr(module, name)):
                out.append((info.name, name))
    return out


def test_every_service_function_is_tested() -> None:
    called = called_functions()
    missing = [f"{m}.{f}" for m, f in exported() if (m, f) not in called]
    assert not missing
    assert len(exported()) > 30
