"""MANUAL.md names every source file and folder of the repository."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_source_file_is_in_the_manual() -> None:
    manual = (ROOT / "MANUAL.md").read_text()
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "pokerlab",
            "app",
            "report/*.py",
            "report/*.tex",
            "report/*.bib",
            "docs",
            "notebooks/*.py",
            "Makefile",
            "pyproject.toml",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert listed
    missing = []
    for path in listed:
        name = Path(path).name
        if name == "__init__.py" or (path.endswith(".py.mako") and "script.py.mako" in manual):
            continue
        if path not in manual and f"`{name}`" not in manual and name not in manual:
            missing.append(path)
    assert not missing, missing
