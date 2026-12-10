# Shortcuts; see GUIDE.md. `make setup`, `make data`, `make figures`, `make report`,
# `make check`.

.PHONY: setup data figures report check

setup:
	uv sync --frozen

# The Pluribus hands of the PHH dataset (MIT licence), at a fixed commit, for E7.1.
PHH_COMMIT = e01f44652afcbb6052a0af19beb1ed3eda80fea4
data:
	test -d data/raw/phh || git clone --filter=blob:none --no-checkout https://github.com/uoftcprg/phh-dataset.git data/raw/phh
	cd data/raw/phh && git sparse-checkout set data/pluribus && git checkout -q $(PHH_COMMIT)

# Every experiment at full size (about an hour on a 14-core machine), then the numbers and
# tables of the LaTeX report.
figures:
	uv run python -m pokerlab.experiments all
	uv run python -m report.make_results

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

# Compiles report/main.pdf and docs/derivations.pdf; needs tectonic (brew install tectonic).
report:
	cd report && tectonic main.tex
	cd docs && tectonic derivations.tex
