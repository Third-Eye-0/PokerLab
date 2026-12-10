# PokerLab

**Stochastic modelling, Monte Carlo methods and equilibrium computation for decisions under
uncertainty, with Texas Hold'em as a test bed that has exact answers to check against.**

PokerLab is a local web app and a Python library. Give it a poker situation and it tells
you how often you win, what the next card can do, whether a call pays, what your opponent
probably holds, how much bankroll you need, what the unexploitable strategy is and what
your tournament stack is worth in prize money. Every method is measured against an exact
ground truth, and 25 reproducible experiments report how well each one works.

> **Responsible use.** PokerLab is an offline analysis and educational tool only. It does
> not connect to, read from or assist play on live poker sites, and it must never be used
> for real-time assistance in live online games, which most sites prohibit.

![Demo: picking ace-king of spades and a jack-ten-two flop, reading the chances, the next card and the final hand, changing the bet, then the Tournament and Bankroll pages](docs/screenshots/demo.gif)

*A 50-second tour of the running app ([MP4 version](docs/screenshots/demo.mp4)).*

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (on macOS: `brew install uv`), which installs the
pinned Python and the locked dependencies.

```sh
git clone https://github.com/Third-Eye-0/PokerLab.git
cd PokerLab
uv sync
uv run streamlit run app/Home.py
```

The app opens at <http://localhost:8501> and listens on your own computer only. The first
calculation on some pages takes up to a minute while code compiles and caches build.

## Documentation

| File | What it is for |
| --- | --- |
| [GUIDE.md](GUIDE.md) | Step by step from installation to every page of the app, with example inputs and the results they give |
| [MANUAL.md](MANUAL.md) | Every file and folder: purpose, inputs and outputs |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Rules and checks for changes |

## The app

| Page | What it does |
| --- | --- |
| Your hand | The start page: click your cards and the board; see your chances, what the next card does, the hand you end with, whether to call a bet, more opponents, push or fold |
| Overview | Saved scenarios and recent activity |
| Hand Analyzer | Equity for any spot, charts, outs, and the betting decision with its tree |
| Range Lab | Edit a range on the grid, compare two ranges, update one action by action |
| Opponent Profiles | Player statistics with uncertainty, player types and changepoints |
| Monte Carlo Lab | Estimators against the exact value; error and coverage studies |
| Bankroll and Risk | Risk of ruin, Kelly sizing, simulated paths, stake selection |
| Strategy Lab | Equilibrium solvers, best responses, push/fold charts |
| Tournament (ICM) | Prize equities, risk premium, prize-money push/fold |
| Hand Review | Import, replay and price the decisions of recorded hands |
| What-if | One decision with every assumption on a slider |
| ML Lab | Train and compare models that predict opponents' actions |
| Experiments | Run any registered experiment and download its output |
| Reference | Searchable list of every formula |

Inputs are kept in the page address and can be saved as named scenarios. A link such as
<http://localhost:8501/?y_hand=AsKs&y_board=JsTs2h> opens Your hand with ace-king of spades
on a jack-ten-two flop. To try Hand Review without files of your own, load the bundled
simulated sample.

### Screenshots

![The Your hand page: ace-king of spades on a jack-ten-two flop, with win, split and lose chances and a chart of what each possible next card does](docs/screenshots/your-hand.png)

| | |
| --- | --- |
| ![What the next card does and the hand you end with, counted exactly](docs/screenshots/your-hand-next-card.png) | ![Risk of ruin from the diffusion formula, the Lundberg bound and simulation, with simulated bankroll paths](docs/screenshots/bankroll.png) |
| **Your hand:** the equity after every possible turn card and the chance of each final hand | **Bankroll and Risk:** risk of ruin three ways, and simulated bankroll paths |
| ![CFR exploitability falling with iterations, and the value converging to the linear programme's](docs/screenshots/strategy-lab.png) | ![Prize equities and the risk premium of calling an all-in near the money](docs/screenshots/tournament.png) |
| **Strategy Lab:** CFR converging to the equilibrium of Kuhn poker, checked against a linear programme | **Tournament (ICM):** prize equity, risk premium and bubble factor of an all-in call |

## How it is checked

- Every numerical routine is tested against an independent ground truth: exact
  enumeration, closed-form results, published values or a second method.
- Property-based tests (Hypothesis) check invariants on random inputs, such as the hand
  evaluator's symmetries and ICM equities summing to the prize pool; other tests check that
  equity averages to today's value over every possible next card.
- App tests open every page with default, edge and invalid inputs; bad input is explained
  on the page, never shown as a crash.
- All randomness uses seeded NumPy generators, so every result can be reproduced.

## Using the engines from Python

```python
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.enumeration import enumerate_equity

result = enumerate_equity(
    [parse_range("AsKs"), parse_range("QQ+, AKo")], board=parse_cards("QsJs2d")
)
print(result.equity, result.cases)  # [0.5428 0.4572] 14850
```

## Architecture

```
app/ (Streamlit)  ->  pokerlab/services/  ->  engines in pokerlab/  ->  pokerlab/db/ (SQLite)
```

| Engine | Folder |
| --- | --- |
| Cards, exact equity, Monte Carlo and variance reduction | `pokerlab/core/`, `pokerlab/probability/` |
| Bayesian opponent modelling | `pokerlab/opponent/` |
| Expected value and decision trees | `pokerlab/decision/` |
| Bankroll, risk of ruin and Kelly sizing | `pokerlab/bankroll/` |
| Game theory: CFR family, linear programme, best response | `pokerlab/game_theory/` |
| Tournaments and ICM | `pokerlab/tournament/` |
| Machine learning (scikit-learn) | `pokerlab/ml/` |

`pokerlab/` never imports Streamlit, so every engine works from a script or notebook, and
`app/` imports only `pokerlab.services`. Both rules are enforced by `tests/test_layering.py`.

## Experiments

Experiments E1.1–E7.3 are registered with their parameters, seeds and figures in
`pokerlab/experiments/registry.py`.

```sh
make figures                                                     # all of them, about an hour
uv run python -m pokerlab.experiments E1                         # one group, or one: E1.2
uv run python -m pokerlab.experiments E1 --quick --output out/   # reduced size, quick check
```

Figures (PDF and SVG) go to `report/figures/`; tables and a JSON record with seed,
parameters and git commit go to `report/results/`. Exporting figures needs Chrome or
Chromium (`uv run plotly_get_chrome` installs one). Timings in E1.3, E5.3 and E6.1 depend on
the machine. `notebooks/` holds one notebook per experiment, generated by
`uv run python -m notebooks.make_notebooks`.

The evaluator benchmark is run with
`uv run python -m pokerlab.experiments.benchmark out/benchmark.json`.

## Report

`report/main.tex` is the paper, with `report/refs.bib` as its bibliography.
`report/results.tex` holds every measured number and is generated from `report/results/` by
`uv run python -m report.make_results`. `docs/derivations.tex` proves the identities used.
`make report` compiles both with [tectonic](https://tectonic-typesetting.github.io); for
Overleaf, upload the contents of `report/` and compile with pdfLaTeX.

## Data

- **App database:** `data/pokerlab.db` (override with `POKERLAB_DB`), created and migrated
  on first use (`uv run alembic upgrade head` does it by hand).
- **Your hand histories:** PokerStars-style text files that you choose. Screen names are
  replaced by hashes; nothing watches a folder or connects to a site. Files in
  `data/raw/handhistories/` are also used by the real-data part of E7.1; check that you may
  use them.
- **Public data:** `make data` fetches the 10,000 six-player Pluribus hands of the
  [PHH dataset](https://github.com/uoftcprg/phh-dataset) (MIT licence) at a fixed commit
  into `data/raw/phh/`.

Downloaded data, caches, the database and generated runs are not tracked by git.

## Development

```sh
uv run pre-commit install    # Ruff, formatting and mypy before each commit
make check                   # everything below
uv run pytest
uv run mypy                  # strict
uv run ruff check .
uv run ruff format --check .
```

Continuous integration (`.github/workflows/ci.yml`) runs the same checks on Linux and macOS.
See [CONTRIBUTING.md](CONTRIBUTING.md) before changing code.

## Licence

[MIT](LICENSE).
