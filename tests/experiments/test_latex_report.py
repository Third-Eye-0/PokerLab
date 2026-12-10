"""The LaTeX report. There is no TeX compiler in CI, so this checks structure:
files, keys, labels, macros, environments, and that the generated numbers are current."""

import re
from collections import Counter
from pathlib import Path

from report.make_results import TARGET, render

REPORT = Path(__file__).resolve().parents[2] / "report"


def source() -> str:
    text = (REPORT / "main.tex").read_text()
    return re.sub(r"(?<!\\)%.*", "", text)


def test_the_generated_results_are_current() -> None:
    assert TARGET.read_text() == render()


def test_report_format() -> None:
    text = source()
    assert r"\documentclass[11pt,a4paper]{article}" in text
    assert r"\usepackage[margin=2.2cm]{geometry}" in text
    packages = " ".join(re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", text))
    for name in (
        "amsmath",
        "amssymb",
        "amsthm",
        "graphicx",
        "subcaption",
        "booktabs",
        "siunitx",
        "hyperref",
        "cleveref",
        "natbib",
    ):
        assert name in packages, name
    assert len(re.findall(r"\\section\{", text)) == 10


def test_every_reference_resolves() -> None:
    text = source()
    figures = re.findall(r"\\fig(?:\[[^\]]*\])?\{(E[^}]+)\}", text)
    assert figures
    for name in figures:
        assert (REPORT / "figures" / f"{name}.pdf").exists(), name
    bib = set(re.findall(r"@\w+\{(\w+),", (REPORT / "refs.bib").read_text()))
    assert len(bib) == 22
    cited = {
        key.strip()
        for group in re.findall(r"\\cite[tp]?(?:\[[^\]]*\])*\{([^}]*)\}", text)
        for key in group.split(",")
    }
    assert cited
    assert cited <= bib, cited - bib
    labels = re.findall(r"\\label\{([^}]*)\}", text)
    assert len(labels) == len(set(labels))
    used = {k.strip() for g in re.findall(r"\\[cC]ref\{([^}]*)\}", text) for k in g.split(",")}
    assert used <= set(labels), used - set(labels)


def test_every_macro_is_defined_and_braces_balance() -> None:
    text = source()
    generated = (REPORT / "results.tex").read_text()
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", generated + text))
    prefixes = r"\\((?:mc|om|abs|tab|bk|gt|icm|ml)[A-Z]\w*|v[A-Z]\w*|u[A-Z]\w*)"
    used = set(re.findall(prefixes, text))
    assert len(used) > 50
    assert used <= defined, used - defined
    for content in (text, generated):
        plain = content.replace(r"\{", "").replace(r"\}", "")
        assert plain.count("{") == plain.count("}")
    begun = Counter(re.findall(r"\\begin\{(\w+\*?)\}", text + generated))
    ended = Counter(re.findall(r"\\end\{(\w+\*?)\}", text + generated))
    assert begun == ended


def test_tables_have_as_many_cells_as_columns() -> None:
    generated = (REPORT / "results.tex").read_text()
    tables = re.findall(r"\\begin\{tabular\}\{([lr]+)\}(.*?)\\end\{tabular\}", generated, re.S)
    assert len(tables) > 15
    for columns, body in tables:
        for line in body.splitlines():
            if line.endswith(r"\\"):
                assert len(re.findall(r"(?<!\\)&", line)) == len(columns) - 1, line


def test_derivations_are_well_formed() -> None:
    path = REPORT.parent / "docs" / "derivations.tex"
    text = path.read_text()
    plain = text.replace(r"\{", "").replace(r"\}", "")
    assert plain.count("{") == plain.count("}")
    assert Counter(re.findall(r"\\begin\{(\w+\*?)\}", text)) == Counter(
        re.findall(r"\\end\{(\w+\*?)\}", text)
    )
    assert text.count(r"\[") == text.count(r"\]")
