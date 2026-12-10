"""``python -m notebooks.make_notebooks`` writes one notebook per registered experiment.

Each notebook states the question it answers, shows the stored run (provenance, summary,
tables, figures) and can rerun the experiment. The notebooks are generated: edit this file.
"""

from pathlib import Path
from typing import Any, Final

import nbformat

from pokerlab.experiments.registry import EXPERIMENTS, Experiment

ROOT: Final = Path(__file__).resolve().parents[1]
FOLDER: Final = ROOT / "notebooks"

SETUP: Final = """import json
from pathlib import Path

import pandas as pd
from IPython.display import SVG, display

from pokerlab.experiments.registry import EXPERIMENTS

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists())
experiment = EXPERIMENTS["{id}"]"""

RECORD: Final = """record = json.loads((ROOT / "report" / "results" / "{id}.json").read_text())
for key in ("seed", "git_commit", "run_at_utc", "runtime_seconds", "python", "machine"):
    print(f"{{key}}: {{record[key]}}")
print(json.dumps(record["parameters"], indent=2))
print(json.dumps(record["summary"], indent=2))"""

TABLES: Final = """for name in record["files"]:
    if name.endswith(".csv"):
        table = pd.read_csv(ROOT / "report" / name)
        print(f"{name}: {len(table)} rows")
        display(table.head(20))"""

FIGURES: Final = """for name in experiment.figures:
    display(SVG(filename=str(ROOT / "report" / "figures" / f"{name}.svg")))"""

RERUN: Final = """RERUN = False  # True repeats the experiment here
QUICK = True  # reduced sizes; False takes as long as the registered run
if RERUN:
    output = experiment.run(QUICK, None)
    for figure in output.figures.values():
        figure.show()
    for table in output.tables.values():
        display(table.head(20))"""


QUESTIONS: Final[dict[str, str]] = {
    "E1.1": (
        "**E1.1 Convergence.** Log-log RMSE vs N for each estimator over 50 "
        "benchmark spots. Confirm a slope near \u2212\u00bd."
    ),
    "E1.2": (
        "**E1.2 Coverage.** Run each interval 1,000 times per spot and record "
        "how often it contains the exact equity. Show where Wald under-covers."
    ),
    "E1.3": (
        "**E1.3 Variance-reduction factor and efficiency** for every method, "
        "per spot type (made hands, draws, coin flips, multiway)."
    ),
    "E2.1": (
        "**E2.1** Hierarchical vs fixed-prior vs raw-frequency estimates: log "
        "loss on held-out actions as a function of hands observed."
    ),
    "E2.2": (
        "**E2.2** Range calibration at showdown: reliability diagram of "
        "predicted combo probabilities."
    ),
    "E2.3": (
        "**E2.3** Changepoint detection delay and false-alarm rate on simulated"
        " players who switch style."
    ),
    "E3.1": (
        "**E3.1** Value of information: EV of decisions using the "
        "opponent-specific model vs the population model, played against "
        "scripted bots with known strategies."
    ),
    "E3.2": ("**E3.2** Abstraction granularity vs EV accuracy and run time."),
    "E3.3": (
        "**E3.3** Map of spots where log utility reverses the risk-neutral "
        "decision, as a function of stake / bankroll."
    ),
    "E4.1": (
        "**E4.1** Diffusion vs Lundberg vs exact discrete ruin probability "
        "across bankroll sizes and skewness levels."
    ),
    "E4.2": (
        "**E4.2** Plain vs Siegmund importance sampling: relative error for "
        "ruin risks from 10\u207b\u00b2 to 10\u207b\u2078."
    ),
    "E4.3": ("**E4.3** Growth\u2013drawdown trade-off for c from 0.25 to 2."),
    "E4.4": (
        "**E4.4** Cost of parameter uncertainty: realised growth when sizing by"
        " point estimate vs posterior."
    ),
    "E4.5": ("**E4.5** Optimal stake-switching thresholds vs rules of thumb."),
    "E5.1": (
        "**E5.1** Exploitability vs iterations for all variants on Kuhn and "
        "Leduc. Fit the empirical slope and compare with the \u2212\u00bd bound."
    ),
    "E5.2": ("**E5.2** CFR vs LP agreement: value and strategy distance."),
    "E5.3": ("**E5.3** MCCFR sampling schemes: variance and wall-clock convergence."),
    "E5.4": ("**E5.4** Push/fold equilibrium shift with stack depth from 5 to 25 big blinds."),
    "E5.5": ("**E5.5** Exploitation vs safety frontier for restricted Nash responses."),
    "E6.1": ("**E6.1** DP vs naive vs Monte Carlo: speed and accuracy as n grows."),
    "E6.2": ("**E6.2** Harville bias against simulated tournaments."),
    "E6.3": ("**E6.3** Risk premium as a function of stack distribution and payout structure."),
    "E7.1": (
        "**E7.1** Model comparison on log loss, Brier and calibration, on simulated and real data."
    ),
    "E7.2": ("**E7.2** Learning curves: performance vs number of hands per player."),
    "E7.3": ("**E7.3** Range accuracy with parametric vs learned likelihoods."),
}
"""The question each experiment answers, shown at the top of its notebook."""


def build(experiment: Experiment, question: str) -> Any:
    """The notebook of one experiment."""
    key = experiment.experiment_id
    cells = [
        ("markdown", f"# {key} {experiment.title}\n\n{question}"),
        ("code", SETUP.replace("{id}", key)),
        ("markdown", "## Stored run: provenance, parameters and summary"),
        ("code", RECORD.format(id=key)),
        ("markdown", "## Tables"),
        ("code", TABLES),
        ("markdown", "## Figures"),
        ("code", FIGURES),
        (
            "markdown",
            f"## Rerun\n\nFrom a terminal: `uv run python -m pokerlab.experiments {key}`.",
        ),
        ("code", RERUN),
    ]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(cells):
        make = nbformat.v4.new_code_cell if kind == "code" else nbformat.v4.new_markdown_cell
        cell = make(source)
        cell["id"] = f"cell-{index}"
        notebook["cells"].append(cell)
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return notebook


def notebooks() -> dict[str, str]:
    """File name to file text, for every registered experiment."""
    return {
        f"{key}.ipynb": nbformat.writes(build(e, QUESTIONS[key])) + "\n"
        for key, e in EXPERIMENTS.items()
    }


def main() -> None:
    """Write one notebook per registered experiment."""
    for name, content in notebooks().items():
        (FOLDER / name).write_text(content)


if __name__ == "__main__":
    main()
