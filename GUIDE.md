# PokerLab: step-by-step guide

This guide takes you from a fresh computer to a running app, then through every page with
an example you can type in and the result you should see. Every example below was run in a
browser while this guide was written. For what each file does, see `MANUAL.md`.

PokerLab is an offline study tool. It never connects to a poker site and must not be used
during live play.

---

## Step 1. Install the tools (once)

You need **git** and **uv**. uv installs the right Python and every library by itself.

| System | Commands |
| --- | --- |
| macOS | `xcode-select --install` (gives git), then `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Linux | install git with your package manager, then `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows | install [Git for Windows](https://git-scm.com/download/win), then in PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Close and reopen the terminal, then check:

```sh
git --version
uv --version
```

Optional:

- **Google Chrome or Chromium**, only for saving figures as PDF/SVG (the Experiments page, the
  test suite and `make figures`). Without it, run `uv run plotly_get_chrome -y` after step 2.
- **make** (built into macOS and Linux). On Windows, type the command shown after each `make`
  target in this guide instead.
- **tectonic** (`brew install tectonic`), only to compile the LaTeX paper.

## Step 2. Get the code and install it

```sh
git clone <repository URL> PokerLab
cd PokerLab
uv sync
```

`uv sync` downloads Python 3.12 and the libraries listed in `uv.lock` into `.venv/`. It takes
a minute or two the first time. Run every later command from this `PokerLab` folder.

## Step 3. Start the app

```sh
uv run streamlit run app/Home.py
```

A browser tab opens at **http://localhost:8501**. If it does not, open that address
yourself. Stop the app with `Ctrl+C` in the terminal.

- The first calculation on some pages takes 10–60 seconds: compiled code and the
  push/fold table are prepared once and cached in `data/cache/`.
- Your hands, saved scenarios and runs are kept in `data/pokerlab.db`. To start afresh,
  stop the app and delete that file. To keep a separate database, set `POKERLAB_DB`:
  `POKERLAB_DB=/path/to/other.db uv run streamlit run app/Home.py`.
- Port already in use? `uv run streamlit run app/Home.py --server.port 8502`.

### How inputs work

- Cards: rank then suit, e.g. `As` (ace of spades), `Td` (ten of diamonds), `2c`. Spaces are
  optional: `Js Ts 2h` or `JsTs2h`.
- Ranges: `QQ+` (QQ, KK, AA), `AKs` (suited), `AKo` (offsuit), `AK` (both), `A5s-A2s`,
  `random`, and a weight after a colon: `KQo:0.5`. Separate parts with commas.
- Every page writes its inputs into the address bar, so you can bookmark or share a set-up.
  The **Saved scenarios** box at the bottom of each page stores them by name.
- Wrong input gives a red message (for example `duplicate card` or `not a list of numbers`);
  nothing is computed until it is fixed.

## Step 4. Try each page

Click the page names in the left sidebar ("View 4 more" shows the rest).

### Your hand: the place to start

The app opens on this page. Click cards on the deck: the first two go to **Your cards**, the
next ones to the **Board** (or choose where with the switch above the deck). Click a chosen
card again to take it back; **Clear cards** starts over.

1. Click `A♠`, `K♠`, then `J♠`, `10♠`, `2♥`. With one opponent holding any two cards you
   should see **Win 75.3%, Split 0.9%, Lose 23.8%, Equity 75.7%**, marked exact.
2. **What the next card does**: 38.3% of turn cards raise your equity and 61.7% lower it;
   the deck-shaped chart shows each card (a spade gives 94–100%).
3. **The hand you end with**: flush or better **34.97%**, straight or better 44.96%.
4. **If they bet**: pot `100`, bet `75` → a call needs **30.0%**; against a tight-aggressive
   player's betting hands your equity is **66.0%** and calling gains about 89.9 chips.
5. Clear the cards and pick `7♥ 7♦` with no board: **Short stack: push or fold?** at 10 big
   blinds says push **always** and call **always**.

Change **Opponents**, **They hold** (any two cards, the top 15%, 30% or 50% of hands, or a
custom range such as `QQ+, AK`) and **They play** (used when they bet). The links at the
end of each section open the same spot on the deeper pages.

### Hand Analyzer: equity of a hand

1. Hero hand `AsKs`, Opponents `QhQd`, Board `Js Ts 2h`. Click **Compute equity**.
   You should see **56.0606%** (exact: 555 of 990 runouts win).
2. Several opponents, one per line: hero `7h7d`, opponents `AsKc` and `QsQh` on separate
   lines, board `2c 8d Jh` → hero **8.7486%**.
3. A range: hero `AhAd`, opponent `KK, 77, AKs`, board `Kc 7d 2s` → **19.8990%**, with
   **7** possible opponent combos.
4. Dead cards: example 1 with Dead cards `Qs 9s` → **51.8272%**.
5. Before the flop with an empty board and a small budget (Computation settings →
   Enumeration budget `1000`), the page switches to Monte Carlo and shows a 95% interval.
6. For a betting decision (flop or later, one opponent), open **Betting situation**, tick
   **Analyse the betting decision**, enter the pot including the bet faced, the amount to
   call and the stacks, then compute; the ranked actions are in the **Decision** tab.

### Range Lab: build and compare ranges

- **Edit**: choose a position preset and click **Use preset**, or click cells of the 13 × 13
  grid. `TT+, AQs+` shows **38 combos (2.87% of hands)**.
- **Range against range**: range B such as `random`, then **Compare A with B**.
- **Update by actions**: a prior (`UTG`), a player type, a board and the actions on each
  street; **Update range** shows how the range narrows.

### Opponent Profiles

Simulated players with known behaviour. Seed `99`, players `5`, hands `150`, player `4`, then
**Build profile**: frequencies with credible intervals, the likely player type and
changepoints. A player number above the population size gives a clear message. The
**Imported players** tab uses hands loaded on Hand Review.

### Monte Carlo Lab

Hero `Td9d`, opponents `AA, KK` and `55` (two lines), board `8d 7c 2d`, samples 4096, seed 3,
**Run estimators** → exact equity **53.8483%**, and each estimator's estimate, standard
error and efficiency. **Run the study** compares error against sample size.

### Bankroll and Risk

Win rate `2` bb/100, SD `80`, bankroll `1500`, target `4000`, then **Analyse bankroll**:

- ruin without a target **39.2%** (formula e^(−2μb/σ²) = 0.3916),
- ruin before reaching 4000 **33.7%**,
- bankroll for 5% risk **4,793** bb,
- a simulated estimate next to each formula.

A negative win rate gives 100% ruin. You can paste per-hand results (numbers separated by
commas or spaces) instead of a win rate. **Solve stake policy** finds the bankrolls at which to
move up in stakes.

### Strategy Lab

- Game `kuhn`, any solver, **Run solver** → value to the first player close to
  **−0.0556** (exactly −1/18) and the exploitability falling with iterations.
- Game `leduc`, solver `CFR+`, 300 iterations → value about **−0.0855**.
- **Push or fold**: stack 10 bb, **Solve push/fold** → the push and call charts.

### Tournament (ICM)

Stacks `4000, 2500, 2000, 1500`, payouts `50, 30, 20`, hero `4`, player all in `1`,
**Analyse** → prize equities about **33.15, 26.07, 22.63, 18.15**, and the risk premium of
calling the all-in. Up to 22 players are exact; more are sampled. **Push or fold with prize
money** solves short-stacked play at the bubble.

### Hand Review

1. Click **Load the simulated sample** (60 simulated hands), or upload PokerStars-format `.txt`
   files you are allowed to use and click **Import files**.
2. Pick a hand, move the **Step** slider to replay it.
3. Choose whose decisions to review (files without a "Dealt to" line need a player chosen)
   and click **Review hand** for the EV of each alternative.

Unreadable files are listed with the reason; the rest are imported.

### What-if

Every assumption of one decision on a slider: pot `250`, bet `250`, bluff frequency `0.5` →
break-even equity **33.33%**, best action **call**. Charts show which input matters most.

### ML Lab

Train action predictors on simulated players: players `6`, hands `3000`, two models,
**Train**. Training runs in the background with a progress bar and a stop button; scores
appear when it finishes. **Your hand histories** trains on imported files.

### Experiments and Reference

**Experiments** runs any of the 25 registered experiments (quick sizes from the page) and
offers the figures and tables for download. **Reference** is a searchable list of every
formula.

## Step 5. Run the checks

```sh
make check
```

or, without make:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests take about ten minutes; they need Chrome for the figure-export tests.

## Step 6. Reproduce the results and the paper (optional)

```sh
make data      # downloads 10,000 public Pluribus hands (MIT licence) into data/raw/phh/
make figures   # every experiment at full size: about an hour on a 14-core machine
make report    # compiles report/main.pdf and docs/derivations.pdf (needs tectonic)
```

Without make: `git clone` as in the `Makefile`, `uv run python -m pokerlab.experiments all`,
`uv run python -m report.make_results`, then `tectonic report/main.tex`.

One experiment only, quickly: `uv run python -m pokerlab.experiments E4.2 --quick --output out/`.

## Step 7. Use the library from Python

```python
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.enumeration import enumerate_equity

result = enumerate_equity([parse_range("AsKs"), parse_range("QhQd")], board=parse_cards("JsTs2h"))
print(result.equity)  # about [0.5606, 0.4394]
```

Each folder under `pokerlab/` is described in `MANUAL.md`; the `services` functions are the
simplest entry points.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `uv: command not found` | Reopen the terminal after installing uv, or add `~/.local/bin` to your PATH |
| The page is blank or says "Please wait" for long | The first run compiles code; wait, or reload |
| `Address already in use` | Another app uses port 8501: add `--server.port 8502` |
| Figure export fails with a Chrome error | `uv run plotly_get_chrome -y` |
| Old data or a strange state | Stop the app, delete `data/pokerlab.db` (and `data/cache/` to rebuild caches) |
