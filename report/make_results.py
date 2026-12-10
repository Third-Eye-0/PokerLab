"""``python -m report.make_results`` writes ``report/results.tex``.

Every measured number and table of ``main.tex`` is a LaTeX macro defined there, computed
from the files in ``report/results/``; nothing measured is typed into the report by hand.
"""

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import t as student

REPORT: Final = Path(__file__).resolve().parent
RESULTS: Final = REPORT / "results"
TARGET: Final = REPORT / "results.tex"


def _reader(results: Path) -> Callable[[str], pd.DataFrame]:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(results / f"{name}.csv")

    return read


def _record(results: Path, key: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((results / f"{key}.json").read_text())
    return loaded


def _escape(text: str) -> str:
    for plain, tex in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(plain, tex)
    return text


def _macro(name: str, value: str) -> str:
    if not name.isalpha():
        raise ValueError(f"a LaTeX macro name has letters only: {name!r}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _table(name: str, columns: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return _macro(
        name,
        f"%\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n"
        + " & ".join(header)
        + " \\\\\n\\midrule\n"
        + body
        + "\n\\bottomrule\n\\end{tabular}%\n",
    )


def _pm(value: float, half: float, places: int) -> str:
    return f"${value:.{places}f} \\pm {half:.{places}f}$"


def _span(value: float, low: float, high: float, places: int = 2) -> str:
    return f"{value:.{places}f} [{low:.{places}f}, {high:.{places}f}]"


def _pct(value: float, places: int = 1) -> str:
    return f"{100 * value:.{places}f}"


def _share(value: float, low: float, high: float) -> str:
    return f"{_pct(value, 0)} [{_pct(low, 0)}, {_pct(high, 0)}]"


def _interval(values: "pd.Series[float]") -> tuple[float, float]:
    """Mean over seeds and the half-width of its 95% t interval."""
    array = values.to_numpy(dtype=np.float64)
    spread = array.std(ddof=1) / math.sqrt(array.size)
    return float(array.mean()), float(student.ppf(0.975, array.size - 1) * spread)


def _rows(frame: pd.DataFrame) -> list[Any]:
    return list(frame.itertuples())


def _one(frame: pd.DataFrame, **where: object) -> Any:
    chosen = frame
    for column, value in where.items():
        chosen = chosen[chosen[column] == value]
    if len(chosen) != 1:
        raise ValueError(f"expected one row for {where}, found {len(chosen)}")
    return chosen.iloc[0]


ESTIMATORS: Final = (
    ("plain", "Plain"),
    ("conditional", "Conditional"),
    ("stratified_proportional", "Stratified, proportional"),
    ("stratified_neyman", "Stratified, Neyman (floored)"),
    ("control_variate", "Control variate"),
    ("importance", "Importance"),
    ("importance_self_normalised", "Importance, self-normalised"),
    ("qmc", "Randomised QMC"),
)


def monte_carlo(results: Path) -> list[str]:
    """Macros and tables of E1.1-E1.3."""
    read = _reader(results)
    first = _record(results, "E1.1")
    gate = first["summary"]["acceptance_3_true_se"]
    parameters = first["parameters"]
    slopes, pooled, ratios = read("E1.1_slopes"), read("E1.1_rmse_pooled"), read("E1.3_summary")
    largest = max(parameters["convergence_ns"])
    rows = []
    for key, label in ESTIMATORS:
        slope = _one(slopes, method=key)
        error = _one(pooled, method=key, n=largest)
        ratio = _one(ratios, type="all", method=key)
        rows.append(
            [
                label,
                _pm(slope.slope, slope.ci_half_width, 3) + f" ({slope.spots})",
                f"{1000 * error.rmse:.2f} [{1000 * error.low:.2f}, {1000 * error.high:.2f}]",
                _span(
                    ratio.variance_reduction,
                    ratio.variance_reduction_low,
                    ratio.variance_reduction_high,
                ),
                _span(
                    ratio.efficiency_ratio, ratio.efficiency_ratio_low, ratio.efficiency_ratio_high
                ),
            ]
        )
    coverage = read("E1.2_coverage_by_type")
    covered = []
    for group in ("near-certain", "not near-certain", "all"):
        for interval in ("wald", "wilson"):
            cells = [group, interval.capitalize()]
            for n in (10, 100, 1000, 10000):
                row = _one(coverage, group=group, event="win", interval=interval, n=n)
                cells.append(f"{_pct(row.mean_coverage)} ({_pct(row.min_coverage)})")
            covered.append(cells)
    summary = read("E1.2_coverage_summary")
    thousand = _one(summary, event="win", interval="wilson", n=1000)
    coverage_parameters = _record(results, "E1.2")["parameters"]
    return [
        _macro("mcSpots", str(len(parameters["spots"]))),
        _macro("mcReplicates", str(parameters["convergence_replicates"])),
        _macro("mcRmseN", f"{largest:,}".replace(",", "{,}")),
        _macro("mcPooledSpots", str(first["summary"]["pooled_spots"])),
        _macro("mcGateRuns", f"{int(gate['runs']):,}".replace(",", "{,}")),
        _macro("mcGateRate", _pct(gate["rate"], 2)),
        _macro("mcEfficiencyReplicates", str(parameters["efficiency_replicates"])),
        _macro("mcEfficiencyN", f"{parameters['efficiency_n']:,}".replace(",", "{,}")),
        _macro(
            "mcCoverageReplicates",
            f"{coverage_parameters['coverage_replicates']:,}".replace(",", "{,}"),
        ),
        _macro("mcWilsonInBand", str(int(thousand.spots_in_935_965))),
        _macro("mcWilsonExactInBand", str(int(thousand.exact_spots_in_935_965))),
        _macro("mcWilsonWorst", _pct(thousand.min_coverage)),
        _table(
            "tabEstimators",
            "lllll",
            ["Estimator", "Slope (spots)", r"RMSE $\times 10^3$", "Variance ratio", "Efficiency"],
            rows,
        ),
        _table(
            "tabCoverage",
            "llrrrr",
            ["Spots", "Interval", "$N=10$", "$N=100$", "$N=1{,}000$", "$N=10{,}000$"],
            covered,
        ),
    ]


def opponents(results: Path) -> list[str]:
    """Macros and tables of E2.1-E2.3."""
    read = _reader(results)
    record = _record(results, "E2.1")["parameters"]
    shrink = read("E2.1_summary")
    rows = []
    for statistic in ("vpip", "pfr", "aggression"):
        for hands in (10, 50, 400):
            base = _one(shrink, statistic=statistic, train_hands=hands, method="hierarchical prior")
            cells = [statistic.upper() if statistic != "aggression" else "Aggression", str(hands)]
            cells.append(_pm(base.log_loss, base.half_width, 4))
            for method in ("raw frequency", "uniform prior Beta(1,1)"):
                row = _one(shrink, statistic=statistic, train_hands=hands, method=method)
                cells.append(_pm(row.excess_over_hierarchical, row.excess_half_width, 4))
            rows.append(cells)
    calibration = read("E2.1_hierarchical_calibration")
    alpha, beta = (_one(calibration, parameter=p) for p in ("alpha", "beta"))
    ranges = read("E2.2_summary")
    range_rows = [
        [
            str(r.source).capitalize(),
            _pm(r.log_loss, r.log_loss_half_width, 3),
            _pm(r.calibration_error, r.calibration_error_half_width, 3),
        ]
        for r in _rows(ranges)
    ]
    change = read("E2.3_summary")
    change_rows = []
    for threshold in (0.3, 0.5, 0.7, 0.9):
        row = _one(change, threshold=threshold)
        change_rows.append(
            [
                f"{threshold}",
                _share(row.detection_rate, row.detection_low, row.detection_high),
                f"{row.median_delay:.0f} [{row.delay_q25:.0f}, {row.delay_q75:.0f}]",
                _share(row.false_alarm_players_stationary, row.false_low, row.false_high),
            ]
        )
    return [
        _macro("omReplicates", str(record["replicates"])),
        _macro("omPlayers", str(record["players"])),
        _macro("omTestHands", str(record["test_hands"])),
        _macro("omChangePlayers", str(record["change_players"])),
        _macro(
            "omCalibrationReplicates", f"{record['calibration_replicates']:,}".replace(",", "{,}")
        ),
        _macro("omAlphaCoverage", _pct(alpha.coverage_2se)),
        _macro("omBetaCoverage", _pct(beta.coverage_2se)),
        _macro("omAlphaMean", f"{alpha.mean_estimate:.2f}"),
        _macro("omBetaMean", f"{beta.mean_estimate:.2f}"),
        _table(
            "tabShrinkage",
            "lrlll",
            ["Statistic", "Hands", "Hierarchical log loss", "Excess, raw", r"Excess, Beta$(1,1)$"],
            rows,
        ),
        _table(
            "tabRangeCalibration",
            "lll",
            ["Likelihood parameters", "Log loss of true combo", "Calibration error"],
            range_rows,
        ),
        _macro("omUniformLoss", f"{ranges.uniform_log_loss.iloc[0]:.3f}"),
        _table(
            "tabChangepoint",
            "llll",
            ["Threshold", r"Detected (\%)", "Median delay [quartiles]", r"Stationary flagged (\%)"],
            change_rows,
        ),
    ]


def decisions(results: Path) -> list[str]:
    """Macros and tables of E3.1-E3.3."""
    read = _reader(results)
    value = read("E3.1_summary")
    rows = [
        [
            _escape(str(r.model).capitalize()),
            _pm(r.regret_pct_pot, r.regret_half_width, 2),
            _pct(r.first_action_matches_oracle, 0),
        ]
        for r in _rows(value)
    ]
    abstraction = read("E3.2_summary")
    abstraction_rows = [
        [
            _escape(str(r.variant)),
            _pm(r.mean_abs_error_pct_pot, r.error_half_width, 2),
            _pct(r.action_agreement, 0),
            _pm(r.mean_seconds, r.seconds_half_width, 3),
        ]
        for r in _rows(abstraction)
    ]
    reversal = _record(results, "E3.3")["summary"]
    call = reversal["log_required_equity"]
    fold = reversal["log_indifference_fold"]
    first = _record(results, "E3.1")["parameters"]
    return [
        _macro("vOpponents", str(first["players"])),
        _macro("vSpots", str(first["spots"])),
        _macro("absSpots", str(_record(results, "E3.2")["parameters"]["spots"])),
        _table(
            "tabInformation",
            "llr",
            ["Believed model", r"Loss (\% of pot)", r"Oracle's first action (\%)"],
            rows,
        ),
        _table(
            "tabAbstraction",
            "llrl",
            ["Variant", r"Value error (\% of pot)", r"Same action (\%)", "Seconds"],
            abstraction_rows,
        ),
        _macro("uNeutralEquity", _pct(reversal["risk_neutral_required_equity"])),
        _macro("uLogEquityQuarter", _pct(call["0.25"])),
        _macro("uLogEquityNinety", _pct(call["0.9"])),
        _macro("uNeutralFold", f"{reversal['risk_neutral_indifference_fold']:.3f}"),
        _macro("uLogFoldHalf", f"{fold['0.5']:.3f}"),
        _macro("uReversedShare", _pct(reversal["reversed_share_of_call_raise_grid"])),
    ]


def bankroll(results: Path) -> list[str]:
    """Macros and tables of E4.1-E4.5."""
    read = _reader(results)
    ruin = read("E4.1_ruin")
    ruin_rows = [
        [
            f"{r.skewness:+.1f}",
            f"{r.exact:.5f}",
            f"{r.diffusion:.5f}",
            f"{r.lundberg_bound:.5f}",
        ]
        for r in _rows(ruin[ruin.bankroll == 180])
    ]
    rare = read("E4.2_summary")
    rare_rows = []
    for level in sorted(rare.level.unique(), reverse=True):
        cells = [f"$10^{{{round(math.log10(level))}}}$"]
        for method in ("plain Monte Carlo", "Siegmund importance sampling"):
            row = _one(rare, level=level, method=method)
            if row.share_without_hits == 1:
                cells.append("no hits")
            else:
                cells.append(
                    f"{_pct(row.relative_rmse, 2)} [{_pct(row.relative_rmse_low, 2)}, "
                    f"{_pct(row.relative_rmse_high, 2)}]"
                )
        rare_rows.append(cells)
    kelly = read("E4.3_summary")
    kelly_rows = [
        [
            f"{r.multiple:g}",
            f"{r.growth_over_kelly:.3f}",
            _pm(r.simulated_growth, r.growth_half_width, 3),
            f"{r.halving_probability:.4f}",
            "--"
            if pd.isna(r.simulated_halving)
            else _pm(r.simulated_halving, r.halving_half_width, 4),
        ]
        for r in _rows(kelly)
    ]
    cost = read("E4.4_summary")
    cost_rows = []
    for hands in sorted(cost.hands.unique()):
        cells = [f"{hands:,}".replace(",", "{,}")]
        for sizing in ("point estimate", "population posterior", "half point"):
            row = _one(cost, hands=hands, sizing=sizing)
            cells.append(_pm(row.share_of_oracle_growth, row.half_width, 3))
        cost_rows.append(cells)
    switch = read("E4.5_switch_points")
    start = switch[switch.periods_left == switch.periods_left.max()]
    end = switch[switch.periods_left == switch.periods_left.min()]
    policies = read("E4.5_policies")
    shortfall = policies.groupby("policy").shortfall.max()
    parameters = _record(results, "E4.2")["parameters"]
    return [
        _macro("bkPaths", f"{parameters['paths']:,}".replace(",", "{,}")),
        _macro("bkReplicates", str(parameters["replicates"])),
        _macro("bkPlayers", f"{parameters['players']:,}".replace(",", "{,}")),
        _macro(
            "bkSwitchLow",
            f"{_one(start, switch='NL50 to NL100').bankroll:,.0f}".replace(",", "{,}"),
        ),
        _macro(
            "bkSwitchHigh",
            f"{_one(start, switch='NL100 to NL200').bankroll:,.0f}".replace(",", "{,}"),
        ),
        _macro(
            "bkEndLow", f"{_one(end, switch='NL50 to NL100').bankroll:,.0f}".replace(",", "{,}")
        ),
        _macro(
            "bkEndHigh", f"{_one(end, switch='NL100 to NL200').bankroll:,.0f}".replace(",", "{,}")
        ),
        _macro("bkKellyShortfall", f"{shortfall['one-period Kelly']:.0f}"),
        _macro("bkRuleShortfall", f"{shortfall.max():.0f}"),
        _table(
            "tabRuin",
            "rrrr",
            ["Skewness", "Exact", "Diffusion", "Lundberg bound"],
            ruin_rows,
        ),
        _table(
            "tabRare",
            "rll",
            ["Ruin risk", r"Plain, relative RMSE (\%)", r"Importance sampling (\%)"],
            rare_rows,
        ),
        _table(
            "tabKelly",
            "rrlrl",
            ["Multiple", "$g/g^*$", "Simulated", "$P$(halving)", "Simulated"],
            kelly_rows,
        ),
        _table(
            "tabUncertainty",
            "rlll",
            ["Hands", "Point estimate", "Population posterior", "Half point estimate"],
            cost_rows,
        ),
    ]


def equilibria(results: Path) -> list[str]:
    """Macros and tables of E5.1-E5.5."""
    read = _reader(results)
    slopes, curves = read("E5.1_slopes"), read("E5.1_curves")
    rows = []
    for solver in slopes.solver.unique():
        cells = [str(solver)]
        for game in ("kuhn", "leduc"):
            row = _one(slopes, game=game, solver=solver)
            runs = curves[
                (curves.game == game)
                & (curves.solver == solver)
                & (curves.iteration == row.iterations)
                & (curves.seed >= 0)
            ]
            if len(runs) > 1:
                mean, half = _interval(runs.exploitability_mbb)
                cells.append(f"${mean:.3g} \\pm {half:.2g}$")
            else:
                cells.append(f"{row.final_mbb:.3g}")
            cells.append(f"{row.slope:.2f}")
        rows.append(cells)
    clock = read("E5.3_wall_clock")
    clock_rows = []
    for solver, part in clock.groupby("solver", sort=False):
        last = part[part.iteration == part.iteration.max()]
        if len(last) > 1:
            error, half = _interval(last.exploitability_mbb)
            shown = f"${error:.1f} \\pm {half:.1f}$"
        else:
            shown = f"{last.exploitability_mbb.iloc[0]:.3f}"
        clock_rows.append(
            [
                str(solver),
                f"{int(last.iteration.iloc[0]):,}".replace(",", "{,}"),
                f"{last.seconds.mean():.3f}",
                shown,
                str(len(last)),
            ]
        )
    variance = read("E5.3_variance")
    variance_rows = [
        [
            str(r.game).capitalize(),
            str(r.scheme),
            str(r.player),
            f"{r.total_variance:.2f}",
            f"{r.largest_abs_z:.2f} ({r.slots_tested})",
        ]
        for r in _rows(variance)
    ]
    agreement = read("E5.2_comparison")
    agreement_rows = [
        [
            str(r.game).capitalize(),
            str(r.solver),
            f"{r.lp_value:.6f}",
            f"{r.value:.6f}",
            f"{r.exploitability:.2e}",
            "yes" if r.lp_and_cross_values_in_bracket else "no",
        ]
        for r in _rows(agreement)
    ]
    stacks = read("E5.4_stacks")
    push_rows = []
    for depth in (5, 10, 15, 20, 25):
        row = _one(stacks, stack_bb=depth)
        push_rows.append(
            [str(depth), _pct(row.push_share), _pct(row.call_share), f"{row.value_bb:+.3f}"]
        )
    runs = read("E5.5_runs")
    leduc = runs[runs.game == "leduc"]
    frontier_rows = []
    for model, part in leduc.groupby("model", sort=False):
        for p in (0.5, 0.9, 1.0):
            chosen = part[(part.p - p).abs() < 1e-9]
            cells = [_escape(str(model)), f"{p}"]
            for column in ("gain_mbb", "exploitability_mbb"):
                if len(chosen) > 1:
                    mean, half = _interval(chosen[column])
                    cells.append(f"${mean:.0f} \\pm {half:.0f}$")
                else:
                    cells.append(f"{chosen[column].iloc[0]:.0f}")
            frontier_rows.append(cells)
    noisy = leduc[leduc.model == "estimated, 200 hands"]
    full, most = (noisy[(noisy.p - p).abs() < 1e-9].set_index("seed").gain_mbb for p in (1.0, 0.9))
    change, change_half = _interval(full - most)
    parameters = _record(results, "E5.1")["parameters"]
    return [
        _macro(
            "gtSeeds",
            str(
                parameters["seeds"]
                if isinstance(parameters["seeds"], int)
                else len(parameters["seeds"])
            ),
        ),
        _macro("gtTrustChange", f"${change:.0f} \\pm {change_half:.0f}$"),
        _macro("gtKuhnIterations", f"{parameters['kuhn_iterations']:,}".replace(",", "{,}")),
        _macro("gtLeducIterations", f"{parameters['leduc_iterations']:,}".replace(",", "{,}")),
        _table(
            "tabSolvers",
            "llrlr",
            ["Solver", "Kuhn final (mbb)", "slope", "Leduc final (mbb)", "slope"],
            rows,
        ),
        _table(
            "tabSamplingVariance",
            "llrrr",
            ["Game", "Scheme", "Player", "Total variance", r"Largest $|z|$ of bias (slots)"],
            variance_rows,
        ),
        _table(
            "tabWallClock",
            "lrrrr",
            ["Solver", "Iterations", "Seconds", "Exploitability (mbb)", "Seeds"],
            clock_rows,
        ),
        _table(
            "tabAgreement",
            "llrrrl",
            ["Game", "Solver", "LP value", "CFR value", "Exploitability", "Inside bracket"],
            agreement_rows,
        ),
        _table(
            "tabPushFold",
            "rrrr",
            ["Stack (bb)", r"Push (\%)", r"Call (\%)", "Value to small blind (bb)"],
            push_rows,
        ),
        _table(
            "tabFrontier",
            "lrll",
            ["Opponent model", "$p$", "Gain (mbb)", "Exploitability (mbb)"],
            frontier_rows,
        ),
    ]


def tournaments(results: Path) -> list[str]:
    """Macros and tables of E6.1-E6.3."""
    read = _reader(results)
    methods = read("E6.1_methods")
    rows = []
    for players in (6, 10, 20, 500):
        cells = [str(players)]
        for method in ("enumeration", "subset programme", "Monte Carlo, 100,000"):
            part = methods[(methods.players == players) & (methods.method == method)]
            if part.empty:
                cells.append("--")
                continue
            row = part.iloc[0]
            text = f"{row.seconds:.1f} s" if row.seconds >= 1 else f"{1000 * row.seconds:.3g} ms"
            if method.startswith("Monte"):
                error = (
                    row.rmse_pct_pool if pd.notna(row.rmse_pct_pool) else row.reported_se_pct_pool
                )
                kind = "RMSE" if pd.notna(row.rmse_pct_pool) else "SE"
                text += f", {kind} {error:.3f}"
            cells.append(text)
        rows.append(cells)
    equity = read("E6.2_equity")
    worst = max(_rows(equity), key=lambda r: abs(r.harville_minus_simulated))
    push = read("E6.3_push_fold")
    bubble = push[(push.field == "four equal stacks") & (push.format == "small blind v big blind")]
    push_rows = []
    for decision in ("small blind push", "big blind call"):
        chips = _one(bubble, payoff="chips", decision=decision)
        money = _one(bubble, payoff="ICM", decision=decision)
        push_rows.append([decision.capitalize(), _pct(chips.share), _pct(money.share)])
    parameters = _record(results, "E6.2")["parameters"]
    premium = read("E6.3_risk_premium")
    return [
        _macro("icmReplicates", str(parameters["replicates"])),
        _macro("icmTournaments", f"{parameters['tournaments']:,}".replace(",", "{,}")),
        _macro("icmBias", f"{abs(worst.harville_minus_simulated):.2f}"),
        _macro("icmBiasHalf", f"{worst.half_width:.2f}"),
        _macro("icmBiasField", str(worst.stacks)),
        _macro("icmPremiumMax", _pct(premium.risk_premium.max())),
        _macro("icmGain", f"{push.largest_gain_over_total.max():.1e}"),
        _table(
            "tabIcmMethods",
            "rlll",
            [
                "Players",
                "Enumeration",
                "Subset programme",
                r"100{,}000 samples (error, \% of pool)",
            ],
            rows,
        ),
        _table(
            "tabBubble",
            "lrr",
            ["Decision", r"Chips (\%)", r"Prize money (\%)"],
            push_rows,
        ),
    ]


def learning(results: Path) -> list[str]:
    """Macros and tables of E7.1-E7.3, including the real-data table when it ran."""
    read = _reader(results)
    scores = read("E7.1_scores")
    chosen = scores[
        (scores.features == "with cards")
        & (scores.variant == "raw")
        & (scores.arm == "all players")
    ]
    rows = []
    for task, label in (("response", "Fold/call/raise"), ("bet", "Check/bet")):
        for model in (
            "logistic regression",
            "gradient boosting",
            "neural network",
            "population model",
        ):
            row = _one(chosen, task=task, model=model)
            rows.append(
                [
                    label,
                    model.capitalize(),
                    _pm(row.log_loss, row.log_loss_half, 4),
                    _pm(row.brier, row.brier_half, 4),
                    _pm(row.ece, row.ece_half, 4),
                    _pm(row.mean_abs_error, row.mean_abs_error_half, 4),
                ]
            )
    summary = _record(results, "E7.1")["summary"]
    recovery = {r["task"]: r for r in summary["recovery"]}
    reduction = {r["variant"]: r for r in summary["ece_reduction"]}
    curves = read("E7.2_learning_curves")
    part = curves[(curves.features == "with cards") & (curves.task == "response")]
    sizes = sorted(part.hands_per_player.unique())
    curve_rows = []
    for model in ("logistic regression", "gradient boosting", "neural network", "population model"):
        cells = [model.capitalize()]
        for size in sizes:
            found = part[(part.model == model) & (part.hands_per_player == size)]
            cells.append("--" if found.empty else f"{found.mean_abs_error.iloc[0]:.3f}")
        curve_rows.append(cells)
    largest_half = part.mean_abs_error_half.max()
    ranges = read("E7.3_range_accuracy")
    gains = []
    for arm in (
        "true parametric model",
        "parametric, fitted per player",
        "boosting, all cards",
        "boosting, showdowns only",
    ):
        folded = _one(ranges, subset="did not fold", arm=arm)
        shown = ranges[(ranges.arm == arm) & (ranges.subset != "did not fold")].iloc[0]
        gains.append(
            [
                arm.capitalize(),
                _pm(folded.gain, folded.gain_half, 3),
                _pm(shown.gain, shown.gain_half, 3),
            ]
        )
    parameters = _record(results, "E7.1")["parameters"]
    paired = next(
        d
        for d in _record(results, "E7.3")["summary"]["paired_differences"]
        if (d["subset"], d["first"], d["second"])
        == ("did not fold", "boosting, all cards", "parametric, fitted per player")
    )
    real = summary["real_data"]["status"]
    recorded = _real_table(results) if real == "run" else []
    return [
        _macro("mlReplicates", str(parameters["replicates"])),
        _macro("mlPlayers", str(parameters["players"])),
        _macro("mlHands", f"{parameters['hands']:,}".replace(",", "{,}")),
        _macro(
            "mlResponseError",
            _pm(recovery["response"]["mean_abs_error"], recovery["response"]["half_width"], 3),
        ),
        _macro(
            "mlBetError", _pm(recovery["bet"]["mean_abs_error"], recovery["bet"]["half_width"], 3)
        ),
        _macro(
            "mlIsotonic",
            _pm(reduction["isotonic"]["mean_reduction"], reduction["isotonic"]["half_width"], 4),
        ),
        _macro(
            "mlSigmoid",
            _pm(reduction["sigmoid"]["mean_reduction"], reduction["sigmoid"]["half_width"], 4),
        ),
        _macro("mlRealData", _escape(real)),
        _macro("mlLikelihoodGap", _pm(paired["difference"], paired["half_width"], 3)),
        *recorded,
        _macro("mlCurveHalf", f"{largest_half:.3f}"),
        _table(
            "tabModels",
            "llllll",
            ["Decision", "Model", "Log loss", "Brier", "ECE", "Mean abs. error"],
            rows,
        ),
        _table(
            "tabLearning",
            "l" + "r" * len(sizes),
            ["Training hands per player", *(f"{s:,}".replace(",", "{,}") for s in sizes)],
            curve_rows,
        ),
        _table(
            "tabRangeGain",
            "lll",
            ["Likelihood", "All scored (nats)", "Shown down (nats)"],
            gains,
        ),
    ]


def _real_table(results: Path) -> list[str]:
    """E7.1 on recorded hands: public features, one chronological split, bootstrap intervals
    over test hands."""
    table = _reader(results)("E7.1_real")
    status = _record(results, "E7.1")["summary"]["real_data"]
    rows = []
    labels = {"fold": "Fold/continue", "response": "Fold/call/raise", "bet": "Check/bet"}
    models = ("logistic regression", "gradient boosting", "neural network", "population model")
    for task in ("fold", "response", "bet"):
        for model in models:
            raw = _one(table, task=task, model=model, variant="raw")
            iso = _one(table, task=task, model=model, variant="isotonic")
            rows.append(
                [
                    labels[task],
                    model.capitalize(),
                    f"{raw.log_loss:.3f} [{raw.log_loss_low:.3f}, {raw.log_loss_high:.3f}]",
                    f"{raw.ece:.3f}",
                    f"{iso.ece:.3f}",
                    f"{iso.log_loss - raw.log_loss:+.3f}",
                ]
            )
    raw = table[table.variant == "raw"].set_index(["task", "model"])
    iso = table[table.variant == "isotonic"].set_index(["task", "model"])
    best = raw.groupby(level="task").log_loss.idxmin()
    boosting = raw.xs("gradient boosting", level="model")
    population = raw.xs("population model", level="model")
    gap = population.log_loss - boosting.log_loss
    separated = int((boosting.log_loss_high < population.log_loss_low).sum())
    return [
        _macro("realHands", f"{status['hands']:,}".replace(",", "{,}")),
        _macro("realUnreadable", str(status["unreadable_hands"])),
        _macro("realCells", str(len(raw))),
        *(
            _macro(f"realRows{str(name).capitalize()}", f"{int(rows):,}".replace(",", "{,}"))
            for name, rows in raw.groupby(level="task").rows.first().items()
        ),
        _macro("realEceLower", str(int((iso.ece < raw.ece).sum()))),
        _macro("realLossHigher", str(int((iso.log_loss > raw.log_loss).sum()))),
        _macro("realGapLow", f"{gap.min():.3f}"),
        _macro("realGapHigh", f"{gap.max():.3f}"),
        _macro("realSeparated", str(separated)),
        _macro("realBestBoosting", str(sum(m == "gradient boosting" for _, m in best))),
        _table(
            "tabReal",
            "llllll",
            ["Decision", "Model", r"Log loss [95\%]", "ECE", "ECE, isotonic", r"$\Delta$ log loss"],
            rows,
        ),
    ]


def render(results: Path = RESULTS) -> str:
    """The whole of ``results.tex``."""
    header = [
        "% Generated by `python -m report.make_results` from report/results/. Do not edit.",
    ]
    sections = (monte_carlo, opponents, decisions, bankroll, equilibria, tournaments, learning)
    return "\n".join(header + [line for build in sections for line in build(results)]) + "\n"


def main() -> None:
    """Write ``report/results.tex``."""
    TARGET.write_text(render())


if __name__ == "__main__":
    main()
