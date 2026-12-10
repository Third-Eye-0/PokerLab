# PokerLab manual

What every folder and file is for, what it needs and what it produces. For the mathematics see
`report/main.tex` and `docs/derivations.tex`; `tests/test_manual.py` checks that every source file in the repository is named
here.

PokerLab is an offline analysis and educational tool. It reads only files you give it and data
you fetch yourself with `make data`. It never connects to, reads from or assists play on poker
sites.

## 1. Quick start

| Goal | Command | Needs | Produces |
| --- | --- | --- | --- |
| Install | `make setup` (`uv sync --frozen`) | [uv](https://docs.astral.sh/uv/); Python 3.11+ is installed by uv | `.venv/` |
| Open the app | `uv run streamlit run app/Home.py` | run from the repository root | a local web app on http://localhost:8501 |
| Run every check | `make check` | Chrome or Chromium for figure export (`uv run plotly_get_chrome`) | test report |
| Fetch the public hand data | `make data` | git and internet access | `data/raw/phh/` (10,000 Pluribus hands, MIT licence) |
| Regenerate every result | `make figures` | about an hour of CPU time; `make data` first for the real-data part of E7.1 | `report/figures/`, `report/results/`, `report/results.tex` |
| One experiment | `uv run python -m pokerlab.experiments E4.2 [--quick] [--output DIR]` | an id, a prefix such as `E4`, or `all` | figures, tables and a JSON record in `DIR` (default `report/`) |
| Notebooks | `uv run python -m notebooks.make_notebooks` | the registry | `notebooks/E*.ipynb` |
| Compile the paper | `make report` (or upload `report/` to Overleaf) | [tectonic](https://tectonic-typesetting.github.io) | `report/main.pdf`, `docs/derivations.pdf` |
| Evaluator benchmark | `uv run python -m pokerlab.experiments.benchmark OUT.json` | none | timing record |

Environment variables: `POKERLAB_DB` sets the SQLite file of the app (default
`data/pokerlab.db`). Nothing else is read from the environment.

### Units and conventions used everywhere

- Cards are integers 0–51: rank `c // 4` (0 = deuce, 12 = ace), suit `c % 4`. Text uses `As`,
  `Kh`, `Td`; ranges use `QQ+, AKs, A5s-A2s, KQo:0.5` (a weight after the colon).
- Probabilities and equities are fractions of 1. Chips are as given; bankroll results are in
  big blinds, win rates in bb/100 hands. Times are seconds.
- Every random routine takes an integer seed or a `numpy.random.SeedSequence`. The project
  seed is 20261205.

## 2. Top level

| Path | Purpose |
| --- | --- |
| `README.md` | Overview, setup, responsible use, architecture |
| `LICENSE` | MIT licence |
| `MANUAL.md` | This file |
| `GUIDE.md` | Step-by-step instructions: installing, running the app, examples for every page, checks |
| `CONTRIBUTING.md` | Rules and checks for changes |
| `Makefile` | `setup`, `data`, `figures`, `report`, `check` (see `GUIDE.md`) |
| `pyproject.toml` | Dependencies and the settings of pytest, Ruff and mypy |
| `uv.lock` | Exact dependency versions; `uv sync --frozen` installs them |
| `.python-version` | Python version uv uses (3.12) |
| `alembic.ini` | Database migration settings (`uv run alembic upgrade head`) |
| `.pre-commit-config.yaml` | Ruff, format and mypy on every commit (`uv run pre-commit install`) |
| `.github/workflows/ci.yml` | GitHub Actions: lint, types and tests with Python 3.12 on Linux and macOS, tests with 3.11 on Linux |
| `.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md` | Forms for bug reports, feature requests and pull requests |
| `.gitignore` | Keeps the database, caches, `data/raw/` and trained models out of git |

## 3. `pokerlab/` – the mathematics

Pure Python, NumPy, SciPy, Numba and scikit-learn. It never imports Streamlit, so every
function can be used from a script or notebook. `pokerlab/__init__.py` only describes the
package; `py.typed` tells type checkers that the package has type hints.

### 3.1 `pokerlab/core/` – cards and hand evaluation

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `card.py` | Card integers, 52-bit masks, the 1,326 two-card combos (`COMBOS`) | card ints | masks, combo indices |
| `notation.py` | `parse_card(s)`, `parse_cards`, `parse_range`, `format_card(s)` | text such as `"AsKs"`, `"QQ+, AKo"` | card tuples; a weight vector over the 1,326 combos |
| `tables.py` | Lookup tables over 13-bit rank masks (straights, flushes) | – | NumPy tables |
| `evaluator.py` | Five- to seven-card evaluator: strength, category, best five | 5–7 cards | integer strength (higher wins, equal ties) |
| `deck.py` | Drawing cards by sequential index selection from uniforms | uniforms in [0,1), dead mask | cards |
| `game_state.py` | Heads-up post-flop betting state (pot, stacks, to call) | amounts | a validated state |
| `jit.py` | Numba wrappers with a pure-Python fallback; a lock for parallel kernels | functions | compiled kernels |

### 3.2 `pokerlab/probability/` – exact equity and Monte Carlo

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `enumeration.py` | Exact win/tie/loss/equity by complete enumeration, suit-symmetry reduction, case budget | hands or weighted ranges per player, board, dead cards | `EquityResult` |
| `monte_carlo.py` | `Spot`, deal samplers and the plain estimator | spot, samples, seed | estimate, SE, Wilson interval |
| `variance_reduction.py` | Conditional, stratified, control-variate and importance-sampling estimators; estimator registry | spot, samples, seed | estimates |
| `qmc.py` | Randomised quasi-Monte Carlo (scrambled Sobol) | spot, samples, scramblings, seed | estimate and SE |
| `intervals.py` | Wald, Wilson and t intervals | estimate, n, level | interval |
| `analysis.py` | Equity per opponent combo, per street, after each next card; outs; `final_categories` (exact chance of each final hand category over every board completion) | hero hand, opponent range, board | breakdown tables, category probabilities |
| `strength.py` | Exact equity of each combo against a random hand; preflop class equities | board | arrays |

### 3.3 `pokerlab/opponent/` – Bayesian opponent modelling

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `ranges.py` | 13 × 13 grid, position presets, top-x% ranges | weights or a position | grid arrays |
| `bayes_update.py` | The Bayes update of a range; card removal; normalisation | prior weights, likelihood per combo | posterior |
| `likelihood.py` | Value/bluff action likelihood P(a \| h, s), fitting by maximum likelihood or MAP | parameters, hand strengths, observations | probability tables, fitted parameters |
| `stats.py` | VPIP, PFR, aggression and others as Beta–Binomial posteriors; forgetting | counts | posterior mean and credible interval |
| `hierarchical.py` | Empirical-Bayes fit of Beta(α, β) to a population, with standard errors | successes and trials per player | α, β, SEs, shrunk estimates |
| `changepoint.py` | Bayesian online changepoint detection for a 0/1 sequence | sequence, hazard, prior | run-length posterior, alarms |
| `profiling.py` | Player types by a scikit-learn Gaussian mixture | statistics per player | membership probabilities |
| `bots.py` | Heads-up simulator with bots of known behaviour (ground truth) | styles, hands, seed | `HandRecord`s with true probabilities |
| `records.py` | Hand and action records shaped after the database schema | – | dataclasses |
| `replay.py` | Replays records into observations and range updates | records | observation tables |

### 3.4 `pokerlab/decision/` – expected value and decisions

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `pot_odds.py` | Break-even equity, bluff-catcher frequency, minimum defence | pot, bet, call | fractions |
| `ev.py` | EV of calling and raising | equity, pot, call or raise, fold probability | chips |
| `game_tree.py` | Game trees and backward induction; strategy enumeration check | a tree | values, best actions |
| `betting.py` | Builds a heads-up post-flop tree from a state, ranges and an opponent policy, with action and card abstraction | state, ranges, abstraction | tree |
| `policy.py` | Per-combo opponent behaviour (frequency rule or Module 2 likelihood) | range, frequencies | (1326 × actions) matrices |
| `risk.py` | Outcome distribution, SD, P(loss > x), expected shortfall | outcomes and probabilities | risk measures |
| `utility.py` | CRRA and log utility, certainty equivalents | wealth, γ | utilities |
| `sensitivity.py` | Numerical sensitivities and tornado data | a parametric decision | derivatives |
| `whatif.py` | A parametric single decision and its indifference curve | bet, pot, bluff and fold frequencies, equities | EVs per action |

### 3.5 `pokerlab/bankroll/` – ruin, Kelly and stake selection

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `diffusion.py` | Drift and variance per hand from bb/100 figures | win rate, SD per 100 | `Diffusion` |
| `ruin.py` | Ruin with or without target, required bankroll, expected exit time | μ, σ, bankroll, target | probabilities, times |
| `steps.py` | Distributions of one step of the walk (empirical, three-point, exponential) | results or parameters | step law |
| `lundberg.py` | Lundberg exponent R and bound e^(−Rb) | step law | R, bound |
| `lattice.py` | Exact ruin and drawdown for integer-step walks (linear systems) | step law, bankroll | exact values |
| `kelly.py` | Kelly fraction, growth g(f), drawdown law | μ, σ, multiple | fractions, probabilities |
| `posterior.py` | Posterior of the win rate, predictive ruin, hands needed | hands, observed rate | posterior, probabilities |
| `simulate.py` | Euler–Maruyama with Brownian-bridge correction, bootstrap walks, drawdowns | parameters, paths, seed | paths and estimates |
| `rare_event.py` | Siegmund importance sampling for small ruin probabilities | step law, bankroll, paths, seed | estimate and SE |
| `stake_policy.py` | Dynamic programme choosing a stake per bankroll | stakes, horizon, outside wealth | policy and values |

### 3.6 `pokerlab/game_theory/` – equilibria

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `games/__init__.py` | Game definitions package | – | – |
| `games/base.py` | Two-player zero-sum extensive-form game protocol | – | – |
| `games/kuhn.py`, `games/leduc.py` | Kuhn poker; Leduc hold'em | – | game objects |
| `games/pushfold.py` | Heads-up push or fold with the exact 169 × 169 equity matrix (cached in `data/cache/`) | effective stack | game |
| `games/flop_subgame.py` | Abstracted flop subgame with real cards | board, ranges, pot, stack, seed | game |
| `tree.py` | Compiles a game into flat arrays | game | `Arrays` |
| `kernels.py` | Compiled tree passes | arrays | values, regrets |
| `cfr.py`, `cfr_plus.py`, `dcfr.py`, `mccfr.py`, `fictitious_play.py` | Vanilla CFR, CFR+, discounted and linear CFR, Monte Carlo CFR (external, outcome), fictitious play | game, iterations, seed | average strategy, convergence trace |
| `best_response.py` | Best response by full traversal | game, strategy | value, response |
| `exploitability.py` | Exploitability in chips or mbb/hand | game, strategy | number |
| `sequence_form_lp.py` | Sequence-form linear programme (HiGHS) | game | value, strategies |
| `rnr.py` | Restricted Nash response | game, opponent model, p | strategy, gain, exploitability |
| `reference.py` | Plain recursive CFR used only to check the compiled kernels | game | strategies |

### 3.7 `pokerlab/tournament/` – ICM

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `field.py` | Validated stacks and prizes | stacks, payouts | `Field` |
| `icm_naive.py`, `icm_dp.py`, `icm_mc.py` | Malmuth–Harville equity by enumeration (n ≤ 10), subset programme (n ≤ 22), sampling | field (and samples, seed) | equities, place probabilities |
| `malmuth_weitzman.py` | The Malmuth–Weitzman alternative | field | equities |
| `risk_premium.py` | Required equity, risk premium, bubble factor | field, hero, villain | fractions |
| `icm_pushfold.py` | Push/fold with prize-money payoffs, certified by best-response gain | stacks, payouts, format | strategies, certificate |
| `three_way.py` | Card statistics of three starting-hand classes | seed | probability tables |
| `simulator.py` | Tournaments as random all-ins between equal players | stacks, tournaments, seed | finishing frequencies |

### 3.8 `pokerlab/ml/` – action prediction

| File | Purpose | Main inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `parser.py` | PokerStars-format text parser with pot and net-result checks; pseudonymises names | text of `.txt` history files | `ParsedHand`s and error messages |
| `phh.py` | Converts PHH (`.phh`, TOML) hands into PokerStars text for the parser | `.phh` files | text and error messages |
| `writer.py` | Writes simulated hands as PokerStars text | `HandRecord`s | text |
| `hands.py` | One hand shape for simulated and parsed hands; chronological ordering | parsed or simulated hands | `TableHand`s |
| `dataset.py` | Simulated data with true probabilities; chronological train/calibration/test split | players, hands, seed | hands and blocks |
| `features.py` | Decision features from earlier hands only | hands, fitted priors | a feature table |
| `models.py` | Tasks (fold, response, bet) and scikit-learn pipelines | – | pipelines |
| `tuning.py` | Grid search on time-series folds | table, task, model, seed | `Fitted` model |
| `calibration.py` | ECE, Brier decomposition, reliability curves, isotonic and sigmoid recalibration | predictions, labels | scores, recalibrated model |
| `evaluation.py` | Scores, player hold-out, permutation importance | fitted model, test rows | score records |
| `likelihood.py` | A learned P(a \| features) used as a range likelihood | training table | likelihood |
| `range_accuracy.py` | Information about the true hand in a range estimate | hands, likelihood | gains in nats |
| `real.py` | Comparison of models on recorded hands (`.txt` and `.phh`) | file paths, seed | score table with bootstrap intervals |

### 3.9 `pokerlab/db/` – storage

| File | Purpose | Inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `models.py` | SQLAlchemy models of hands, players, actions, statistics, runs, jobs, notes | – | tables |
| `session.py` | Engine and sessions; migrates on first use | `POKERLAB_DB` or `data/pokerlab.db` | sessions |
| `repositories.py` | Reading and writing parsed hands | session, hands | rows |
| `migrations/env.py` | Alembic environment | `alembic.ini` | – |
| `migrations/script.py.mako` | Template for new migrations | – | – |
| `migrations/versions/0001_initial_schema.py`, `0002_dealt_player.py` | Schema migrations | – | – |

### 3.10 `pokerlab/services/` – the only API the app uses

All take plain values or small dataclasses and return dataclasses; probabilities are fractions.

| File | Functions (inputs) |
| --- | --- |
| `__init__.py` | Package description |
| `equity_service.py` | `equity(request)`, `compare_estimators(request, methods, samples, seed)`, `breakdown(request)`, `convergence(request, samples, seed, batches)`, `rmse_study(...)`, `coverage_study(...)`; a request holds hero hand, opponent ranges, board, dead cards, method and samples |
| `range_service.py` | `presets(position)`, `update_range(prior, actions, player, dead)`, `grid(expression, dead)`, `toggle_cell(...)`, `top_percent(percent)`, `versus(first, second, board, dead, samples, seed)` |
| `opponent_service.py` | `population(seed, players, hands)`, `profile(player_id, ...)`, `beta_density(alpha, beta, points)` |
| `decision_service.py` | `analyze(request)`, `solve_tree(request, depth)`, `what_if(scenario, gamma, bankroll, grid)`, `indifference_curve(scenario, points)` |
| `bankroll_service.py` | `ruin_report(source, bankroll, target, risk, paths, seed)`, `kelly_report(source, multiple)`, `simulate(...)`, `stake_policy(...)`, `stake_bands(hands, ...)`; `source` is a win rate and SD or per-hand results |
| `solver_service.py` | `run(game, variant, iterations, seed, ...)`, `lp_solve(game)`, `load_run(run_id)`, `strategy(run_id)`, `push_fold(stack)` |
| `icm_service.py` | `equity(stacks, payouts, samples, seed)`, `allin(stacks, payouts, hero, villain, posted)`, `push_fold(stacks, payouts, form, seats)` |
| `ml_service.py` | `train(config, seed)`, `metrics(model_id)`, `train_on_histories(files, seed)`, `learning_curves(config, seed, fractions)` |
| `hands_service.py` | `import_files(files, anonymise)`, `sample_history(...)`, `list_hands(filters)`, `get_hand(id)`, `review(id, settings)`, `add_note(id, text)`, `players()`, `results(player)` |
| `experiment_service.py` | `list_experiments()`, `run(experiment_id, seed, quick)`, `runs(experiment_id)`, `figures(run_id)` |
| `jobs.py` | `submit(kind, params, seed)`, `status(job_id)`, `cancel(job_id)`, `recent(limit)`, `shutdown()`: background processes recorded in the database |
| `progress.py` | `check(report, fraction, message)`: cooperative cancellation |
| `scenario_service.py` | `save(name, page, values)`, `load(name)`, `list_scenarios(page)`, `delete(name)`, `recent_activity(limit)` |
| `cards_service.py` | `deck()`, `split(text)` |
| `spot_service.py` | For the "Your hand" page: `HandSetup(hand, board, opponents, holding, custom_range, style)`, then `chances(setup)`, `next_cards(setup)`, `final_hand(setup)`, `facing_bet(setup, pot, bet)`, `by_opponents(setup, counts)`, `short_stack(hand, stack)`, `starting_hand(hand)`, `top_share(hand)` |
| `reference_service.py` | `search(query, topic)`, `topics()`: the formula glossary |

### 3.11 `pokerlab/experiments/` – experiments E1.1–E7.3

| File | Purpose | Inputs | Output |
| --- | --- | --- | --- |
| `__init__.py` | Package description | – | – |
| `__main__.py` | Command line: `python -m pokerlab.experiments IDS [--quick] [--output DIR]` | ids, prefix or `all` | files in `DIR/figures`, `DIR/results` |
| `registry.py` | The 25 experiments: title, configuration (parameters, seed), figure names | – | `EXPERIMENTS` |
| `export.py` | Writes PDF/SVG figures, CSV tables and a JSON record (seed, parameters, git commit, run time) | an `ExperimentOutput` | files |
| `plotting_style.py` | The shared Plotly template | – | template |
| `e1_mc.py`, `e1_spots.py` | E1.1–E1.3 and the 50 benchmark spots | `E1Config` | outputs |
| `e2_opponent.py` | E2.1–E2.3 | `E2Config` | outputs |
| `e3_voi.py`, `e3_decision.py` | E3.1; E3.2–E3.3 | configs | outputs |
| `e4_bankroll.py`, `e4_checks.py` | E4.1–E4.5; the 25 pre-registered closed-form checks | `E4Config` | outputs |
| `e5_games.py` | E5.1–E5.5 | `E5Config` | outputs |
| `e6_tournament.py` | E6.1–E6.3 | `E6Config` | outputs |
| `e7_ml.py` | E7.1–E7.3; E7.1 also scores recorded hands in `data/raw/handhistories/*.txt` and `data/raw/phh/data/pluribus/**/*.phh` when present | `E7Config` | outputs |
| `benchmark.py` | Evaluator speed benchmark | output path | JSON |

Each configuration class has a `quick()` variant with small sizes for checking.

## 4. `app/` – the Streamlit front end

Imports only `pokerlab.services`. Inputs live in the page address and can be saved as
scenarios.

| Path | Purpose |
| --- | --- |
| `app/Home.py` | Entry point and navigation; four-colour deck switch |
| `app/.streamlit/config.toml` | Theme and server settings (localhost only) |
| `app/components/__init__.py` | Package |
| `app/components/cards.py` | Card images, four-colour deck, 52-card picker, and the clickable deck that fills hand and board (`deck`) |
| `app/components/notice.py` | The responsible-use notice, shown on the first page and on Overview |
| `app/components/range_grid.py` | Range heat map and click-to-edit grid |
| `app/components/table_figure.py` | Poker table drawing |
| `app/components/tree_figure.py` | Game-tree diagram |
| `app/components/math_panel.py` | "Show the math" panel |
| `app/components/state.py` | URL state and saved scenarios |
| `app/components/job_panel.py` | Progress, stop button and history of background runs |
| `app/views/your_hand.py` | The page the app opens on: click your cards and the board → chances now, what the next card does, the final hand, whether to call a bet, more opponents, push or fold, links to the other pages |
| `app/views/home.py` | Overview (the Home page): saved scenarios and recent activity |
| `app/views/hand_analyzer.py` | Hero hand, opponent ranges, board → equity, charts, outs, decision |
| `app/views/range_lab.py` | Edit ranges, range against range, update by actions |
| `app/views/opponent_profiles.py` | Statistics with intervals, types, changepoints (simulated or imported players) |
| `app/views/monte_carlo_lab.py` | Estimators against the exact value; RMSE and coverage studies |
| `app/views/bankroll.py` | Win rate, SD and bankroll (or a results file) → ruin, Kelly, paths, stake policy |
| `app/views/strategy_lab.py` | Solvers, convergence, LP comparison, best responses, push/fold |
| `app/views/tournament.py` | Stacks and payouts → ICM equities, all-in analysis, push/fold |
| `app/views/hand_review.py` | Upload PokerStars `.txt` files (or the bundled sample) → replay and EV review |
| `app/views/what_if.py` | One decision with every assumption on a slider |
| `app/views/ml_lab.py` | Train and compare action predictors (simulated or uploaded hands) |
| `app/views/experiments.py` | Run a registered experiment, browse and download its output |
| `app/views/reference.py` | Searchable formulas |

The page scripts are in `views/`, not `pages/`: a folder named `pages/` makes Streamlit bypass
the navigation on deep links.

## 5. Data

| Path | In git | Purpose |
| --- | --- | --- |
| `data/sample_hands/simulated_sample.txt` | yes | 60 simulated hands (four bots) for trying Hand Review |
| `data/pokerlab.db` | no | The app's SQLite database, created on first use |
| `data/cache/` | no | Cached push/fold equity matrix and Numba caches |
| `data/experiments/`, `data/models/` | no | Runs started from the app; trained models (load only models you created) |
| `data/raw/handhistories/` | no | Your own PokerStars `.txt` files, if you have the right to use them |
| `data/raw/phh/` | no | `make data`: the Pluribus hands of the PHH dataset at commit `e01f446`, MIT licence |

## 6. `report/`, `docs/`, `notebooks/`

| Path | Purpose | Produced by |
| --- | --- | --- |
| `report/main.tex` | The paper | hand-written |
| `report/refs.bib` | Bibliography, checked against Crossref, Semantic Scholar and arXiv | hand-written |
| `report/results.tex` | Every measured number and table of the paper as LaTeX macros | `python -m report.make_results` |
| `report/make_results.py` | Generator of `results.tex` from `report/results/` | – |
| `report/figures/` | 76 figure files (PDF and SVG) | experiments |
| `report/results/` | CSV tables and one JSON provenance record per experiment | experiments |
| `docs/derivations.tex` | Proofs of the identities used | hand-written |
| `docs/screenshots/` | App screenshots and the demo shown in the README: `your-hand.png`, `your-hand-next-card.png`, `bankroll.png`, `strategy-lab.png`, `tournament.png`, `demo.gif` (50-second tour) and `demo.mp4` (the same tour as video) | captured from the running app |
| `notebooks/E*.ipynb` | One notebook per experiment: stored run, tables, figures, optional rerun | `notebooks/make_notebooks.py` |
| `notebooks/make_notebooks.py` | Notebook generator | – |

## 7. `tests/`

`uv run pytest` runs about 830 tests in 6–8 minutes; vector export needs Chrome.

| Folder | What it checks |
| --- | --- |
| `tests/core/` | Category counts over all 5- and 7-card hands, evaluator against a naive reference, notation, thread safety |
| `tests/probability/` | Enumeration against brute force and published matchups; Monte Carlo within 3 true SE; interval coverage |
| `tests/opponent/` | Bayes properties (Hypothesis), shrinkage, hierarchical recovery, changepoint recursion, simulator |
| `tests/decision/` | EVs against hand calculations, trees against strategy enumeration |
| `tests/bankroll/` | Closed forms against simulation |
| `tests/game_theory/` | Kuhn value −1/18, LP agreement, best responses, sampled regrets |
| `tests/tournament/` | ICM methods against each other and hand-computed cases |
| `tests/ml/` | Parser, PHH conversion (and, after `make data`, all 10,000 Pluribus hands against their finishing stacks), leakage, recovery, calibration |
| `tests/db/` | Migrations equal the models; stored hands read back unchanged |
| `tests/services/` | Every service function, jobs and cancellation |
| `tests/app/` | Every page under Streamlit AppTest and the main user flows |
| `tests/experiments/` | Experiments in quick mode, registry, notebooks, LaTeX structure |
| `tests/support/` | Reference implementations used only by tests |
| `tests/test_layering.py` | `pokerlab/` never imports Streamlit; `app/` imports only services |
| `tests/test_manual.py` | Every source file is named in this manual |

## 8. Known limitations

See section 10 of the paper. In short: opponents are
simulated except in the real-data part of E7.1; recorded hands show cards only at showdown;
equilibria are exact only in small games; ICM ignores skill; timings depend on the machine.
