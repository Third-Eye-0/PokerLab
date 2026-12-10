"""Registry of experiments."""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final

from pokerlab.experiments import (
    e1_mc,
    e2_opponent,
    e3_decision,
    e3_voi,
    e4_bankroll,
    e5_games,
    e6_tournament,
    e7_ml,
)
from pokerlab.experiments.export import ExperimentOutput, GitState, git_state, save


@dataclass(frozen=True)
class Experiment:
    """A registered experiment: its parameters and seed (the defaults of
    ``config``) and the names of the figures it defines. ``run(quick, seed)`` uses reduced
    sizes when ``quick`` and the registered seed when ``seed`` is None."""

    experiment_id: str
    title: str
    config: Any
    function: Callable[[Any], ExperimentOutput]
    figures: tuple[str, ...]

    def settings(self, quick: bool = False, seed: int | None = None) -> Any:
        """The configuration, full or quick, with an optional other seed."""
        config = self.config.quick() if quick else self.config()
        return config if seed is None else replace(config, seed=seed)

    @property
    def seed(self) -> int:
        """The registered seed."""
        return int(self.settings().seed)

    def parameters(self, quick: bool = False) -> dict[str, Any]:
        """The configuration as a dictionary."""
        return asdict(self.settings(quick))

    def run(self, quick: bool, seed: int | None = None) -> ExperimentOutput:
        """Run the experiment and check that it made exactly the registered figures."""
        output = self.function(self.settings(quick, seed))
        if sorted(output.figures) != sorted(self.figures):
            raise RuntimeError(
                f"{self.experiment_id} produced {sorted(output.figures)}, "
                f"registered {sorted(self.figures)}"
            )
        return output


EXPERIMENTS: Final[dict[str, Experiment]] = {
    e.experiment_id: e
    for e in (
        Experiment(
            "E1.1",
            "Convergence of equity estimators",
            e1_mc.E1Config,
            e1_mc.convergence,
            ("E1.1_convergence",),
        ),
        Experiment(
            "E1.2",
            "Coverage of Wald and Wilson intervals",
            e1_mc.E1Config,
            e1_mc.coverage,
            ("E1.2_coverage_by_n", "E1.2_coverage_by_spot"),
        ),
        Experiment(
            "E1.3",
            "Variance reduction and efficiency",
            e1_mc.E1Config,
            e1_mc.efficiency,
            ("E1.3_efficiency", "E1.3_variance_reduction"),
        ),
        Experiment(
            "E2.1",
            "Shrinkage against raw frequencies",
            e2_opponent.E2Config,
            e2_opponent.shrinkage,
            ("E2.1_shrinkage",),
        ),
        Experiment(
            "E2.2",
            "Calibration of range posteriors",
            e2_opponent.E2Config,
            e2_opponent.reliability,
            ("E2.2_reliability",),
        ),
        Experiment(
            "E2.3",
            "Changepoint detection",
            e2_opponent.E2Config,
            e2_opponent.changepoint,
            ("E2.3_changepoint",),
        ),
        Experiment(
            "E3.1",
            "Value of opponent-specific information",
            e3_voi.VoiConfig,
            e3_voi.value_of_information,
            ("E3.1_value_of_information",),
        ),
        Experiment(
            "E3.2",
            "Abstraction granularity",
            e3_decision.E3Config,
            e3_decision.abstraction_accuracy,
            ("E3.2_abstraction",),
        ),
        Experiment(
            "E3.3",
            "Utility reversals",
            e3_decision.E3Config,
            e3_decision.utility_reversals,
            ("E3.3_call_threshold", "E3.3_reversal_map"),
        ),
        Experiment(
            "E4.1",
            "Diffusion against exact ruin",
            e4_bankroll.E4Config,
            e4_bankroll.diffusion_accuracy,
            ("E4.1_ruin_accuracy",),
        ),
        Experiment(
            "E4.2",
            "Rare-event importance sampling",
            e4_bankroll.E4Config,
            e4_bankroll.rare_events,
            ("E4.2_rare_events",),
        ),
        Experiment(
            "E4.3",
            "Growth and drawdown",
            e4_bankroll.E4Config,
            e4_bankroll.growth_drawdown,
            ("E4.3_growth_drawdown",),
        ),
        Experiment(
            "E4.4",
            "Cost of parameter uncertainty",
            e4_bankroll.E4Config,
            e4_bankroll.parameter_uncertainty,
            ("E4.4_uncertainty",),
        ),
        Experiment(
            "E4.5",
            "Stake switching",
            e4_bankroll.E4Config,
            e4_bankroll.stake_switching,
            ("E4.5_stake_switching",),
        ),
        Experiment(
            "E5.1",
            "Convergence of equilibrium solvers",
            e5_games.E5Config,
            e5_games.convergence,
            ("E5.1_convergence", "E5.1_current_and_average", "E5.1_regret_and_value"),
        ),
        Experiment(
            "E5.2",
            "CFR against the linear programme",
            e5_games.E5Config,
            e5_games.agreement,
            ("E5.2_cfr_against_lp",),
        ),
        Experiment(
            "E5.3",
            "Sampling variance and wall-clock time",
            e5_games.E5Config,
            e5_games.sampling,
            ("E5.3_wall_clock",),
        ),
        Experiment(
            "E5.4",
            "Push/fold by stack depth",
            e5_games.E5Config,
            e5_games.push_fold,
            ("E5.4_call_charts", "E5.4_push_charts", "E5.4_ranges"),
        ),
        Experiment(
            "E5.5",
            "Restricted Nash response frontier",
            e5_games.E5Config,
            e5_games.restricted,
            ("E5.5_frontier",),
        ),
        Experiment(
            "E6.1",
            "ICM methods: speed and accuracy",
            e6_tournament.E6Config,
            e6_tournament.methods,
            ("E6.1_methods",),
        ),
        Experiment(
            "E6.2",
            "Harville bias",
            e6_tournament.E6Config,
            e6_tournament.harville_bias,
            ("E6.2_bias",),
        ),
        Experiment(
            "E6.3",
            "Risk premium and prize-money push/fold",
            e6_tournament.E6Config,
            e6_tournament.risk_premiums,
            ("E6.3_push_fold", "E6.3_risk_premium"),
        ),
        Experiment(
            "E7.1",
            "Action prediction: model comparison",
            e7_ml.E7Config,
            e7_ml.comparison,
            (
                "E7.1_ece_reduction",
                "E7.1_excess_log_loss",
                "E7.1_importance",
                "E7.1_recovery",
                "E7.1_reliability",
            ),
        ),
        Experiment(
            "E7.2",
            "Action prediction: learning curves",
            e7_ml.E7Config,
            e7_ml.learning_curves,
            ("E7.2_excess_log_loss", "E7.2_mean_abs_error"),
        ),
        Experiment(
            "E7.3",
            "Range accuracy: parametric and learned",
            e7_ml.E7Config,
            e7_ml.range_scores,
            ("E7.3_range_accuracy",),
        ),
    )
}


def select(names: list[str]) -> list[Experiment]:
    """Resolve ids, id prefixes such as ``E1``, or ``all``, preserving registry order."""
    chosen: set[str] = set()
    for name in names:
        if name.lower() == "all":
            matches = set(EXPERIMENTS)
        else:
            key = name.upper()
            matches = {i for i in EXPERIMENTS if i == key or i.startswith(f"{key}.")}
        if not matches:
            raise ValueError(f"unknown experiment {name!r}; known: {', '.join(EXPERIMENTS)}")
        chosen |= matches
    return [e for i, e in EXPERIMENTS.items() if i in chosen]


def run_experiments(
    names: list[str], directory: Path, *, quick: bool = False, state: GitState | None = None
) -> list[Path]:
    """Run the selected experiments and save their outputs under ``directory``."""
    experiments = select(names)
    # Read the commit once, before any output file changes the working tree.
    commit = state or git_state()
    written: list[Path] = []
    for experiment in experiments:
        start = time.perf_counter()
        output = experiment.run(quick, None)
        seconds = time.perf_counter() - start
        written += save(output, directory, commit, seconds)
        print(f"{experiment.experiment_id} {experiment.title}: {seconds:.1f} s", flush=True)
    return written
