# Contributing to PokerLab

Thank you for helping. PokerLab is an offline analysis and teaching tool; changes that
connect to, read from or assist play on poker sites are not accepted.

## Set-up

```sh
uv sync
uv run pre-commit install   # Ruff, format and mypy on every commit
```

`GUIDE.md` explains running the app; `MANUAL.md` describes every file.

## Rules for changes

- **Correctness first.** Every numerical routine is tested against an independent reference
  (an exact enumeration, a closed form or a separate implementation), not against itself.
- **No placeholders.** No stubs, mocked results or hard-coded numbers; report numbers come from
  `report/make_results.py`.
- **Types and style.** `uv run mypy` (strict) and `uv run ruff check .` must pass. Every
  public module, class and function has a docstring (Ruff rule D1).
- **Randomness** goes through `numpy.random.Generator` with an explicit seed.
- **Layers.** `pokerlab/` never imports Streamlit; `app/` imports only `pokerlab.services`
  (checked by `tests/test_layering.py`).
- **Machine learning** uses scikit-learn; no hand-written learning algorithms.
- **Decisions.** A change to a formula or a design decision is explained, with its reason,
  in the pull request and in the docstring of the code it affects.
- **New files** are added to `MANUAL.md` (`tests/test_manual.py` checks this).

## Before opening a pull request

```sh
make check   # Ruff, format, mypy and the full test suite
```

If you changed an experiment, rerun it (`uv run python -m pokerlab.experiments E…`) from a
committed tree and regenerate `report/results.tex` with `uv run python -m report.make_results`.
