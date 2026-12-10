"""Evaluation on recorded hands from files the user has chosen.

Real hands show cards only at showdown, so only the public feature set is used, there is no
true probability to compare with, and one chronological split gives one set of scores. The
interval of each log loss comes from resampling whole test hands.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from pokerlab.ml import phh
from pokerlab.ml.calibration import recalibrate
from pokerlab.ml.dataset import blocks, split_hands
from pokerlab.ml.evaluation import evaluate
from pokerlab.ml.features import decision_table, fit_priors
from pokerlab.ml.hands import chronological
from pokerlab.ml.models import MODELS, POPULATION, TASKS
from pokerlab.ml.parser import ParsedHand, parse_text
from pokerlab.ml.tuning import MINIMUM_ROWS, Fitted, train

RESAMPLES: Final = 1000
MINIMUM_HANDS: Final = 500


@dataclass(frozen=True)
class Loaded:
    """Parsed recorded hands, error messages, and the names of the files read."""

    hands: tuple[ParsedHand, ...]
    errors: tuple[str, ...]
    files: tuple[str, ...]


def load(paths: Sequence[Path]) -> Loaded:
    """Parse the given files: PokerStars text, and PHH files (converted together, see
    :mod:`pokerlab.ml.phh`). A hand that appears twice is kept once."""
    hands: dict[str, ParsedHand] = {}
    errors: list[str] = []
    recorded = [p for p in paths if p.suffix == ".phh"]
    if recorded:
        text, failed = phh.convert(recorded)
        result = parse_text(text, "phh")
        errors += failed + [f"phh: {e}" for e in result.errors]
        for hand in result.hands:
            hands.setdefault(f"phh-{hand.site_hand_id}", hand)
    for path in (p for p in paths if p.suffix != ".phh"):
        result = parse_text(path.read_text(encoding="utf-8-sig"), path.name)
        errors += [f"{path.name}: {e}" for e in result.errors]
        for hand in result.hands:
            hands.setdefault(hand.site_hand_id, hand)
    return Loaded(tuple(hands.values()), tuple(errors), tuple(p.name for p in paths))


def _log_loss_interval(
    fitted: Fitted, rows: pd.DataFrame, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile 95% interval of the log loss, resampling hands."""
    task = fitted.task
    labels = task.labels(rows["action"].tolist())
    p = fitted.predict(rows)
    p = p / p.sum(axis=1, keepdims=True)
    index = np.array([task.classes.index(str(v)) for v in labels])
    losses = -np.log(np.clip(p[np.arange(index.size), index], np.finfo(float).eps, 1.0))
    _, hand = np.unique(rows["hand_id"].to_numpy(), return_inverse=True)
    totals = np.bincount(hand, weights=losses)
    counts = np.bincount(hand).astype(np.float64)
    draws = rng.integers(0, totals.size, (RESAMPLES, totals.size))
    found = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(found, [0.025, 0.975])
    return float(low), float(high)


def compare(loaded: Loaded, seed: int) -> pd.DataFrame:
    """Every task and model, raw and isotonically recalibrated, on public features."""
    if len(loaded.hands) < MINIMUM_HANDS:
        raise ValueError(f"need at least {MINIMUM_HANDS} hands, got {len(loaded.hands)}")
    hands, _ = chronological(loaded.hands)
    first, _second = split_hands(len(hands))
    table = decision_table(hands, fit_priors(hands[:first]))
    masks = blocks(table, len(hands))
    rng = np.random.default_rng(seed)
    out = []
    for task in TASKS:
        counts = {k: int(task.rows(table[m]).sum()) for k, m in masks.items()}
        if min(counts.values()) < MINIMUM_ROWS:
            continue
        for model in (*MODELS, POPULATION):
            fitted = train(table[masks["train"]], task, model, "public", seed)
            again = recalibrate(fitted, table[masks["calibration"]], "isotonic")
            test = table[masks["test"]]
            for variant, found in (("raw", fitted), ("isotonic", again)):
                scores = evaluate(found, test).record()
                low, high = _log_loss_interval(found, test[task.rows(test)], rng)
                out.append(
                    {
                        "task": task.name,
                        "model": model,
                        "variant": variant,
                        **scores,
                        "log_loss_low": low,
                        "log_loss_high": high,
                    }
                )
    if not out:
        raise ValueError("no task has enough decisions in every block")
    return pd.DataFrame(out).drop(columns=["mean_abs_error", "excess_log_loss"])
