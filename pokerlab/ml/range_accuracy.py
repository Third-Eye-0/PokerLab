"""How much probability a range estimate puts on the true hand (experiment E7.3).

For a player who did not fold, the posterior after their actions is

    P(h | actions) proportional to prod_t P(a_t | h, s_t),

starting uniform over the combos that avoid the opponent's cards and the board. The score
is log P(true combo) minus the same for the uniform range: the information gained, in nats.
"""

from collections.abc import Mapping
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from pokerlab.core.card import NUM_COMBOS, combo_index
from pokerlab.ml.dataset import Dataset
from pokerlab.ml.likelihood import LearnedLikelihood
from pokerlab.opponent.bayes_update import mask_cards
from pokerlab.opponent.likelihood import (
    AGGRESS,
    CALL,
    CHECK,
    FOLD,
    PlayerModel,
    action_matrix,
    fit_street,
)
from pokerlab.opponent.replay import Strengths, street_observations

FloatArray = npt.NDArray[np.float64]
CHUNK: Final = 200
CODES: Final = {"fold": FOLD, "check": CHECK, "call": CALL, "bet": AGGRESS, "raise": AGGRESS}


def fitted_players(
    data: Dataset, training_hands: int, strengths: Strengths
) -> dict[int, PlayerModel]:
    """A parametric model per player: maximum a posteriori around the population fit,
    from the training hands with all cards."""
    records = data.population.records[:training_hands]
    pooled = street_observations(strengths, records)
    centre = [fit_street(pooled[i]) for i in range(2)]
    out = {}
    for player in data.population.models:
        own = street_observations(strengths, records, player)
        out[player] = PlayerModel(
            fit_street(own[0], centre=centre[0]), fit_street(own[1], centre=centre[1])
        )
    return out


def _targets(data: Dataset, first: int, hands: int) -> list[tuple[int, int]]:
    """(hand, seat) of players who acted and never folded."""
    out = []
    for number in range(first, first + hands):
        record = data.population.records[number]
        for seat in (0, 1):
            own = [a for a in record.actions if a.seat == seat]
            if own and all(a.action != "fold" for a in own):
                out.append((number, seat))
    return out


def score(
    data: Dataset,
    first: int,
    hands: int,
    parametric: Mapping[str, Mapping[int, PlayerModel]],
    learned: Mapping[str, LearnedLikelihood],
    strengths: Strengths,
) -> pd.DataFrame:
    """The gain over uniform of every arm for every scored (hand, player)."""
    targets = _targets(data, first, hands)
    table = data.table[data.table["hand_id"].between(first, first + hands - 1)]
    wanted = set(targets)
    keys = list(zip(table["hand_id"].tolist(), table["seat"].tolist(), strict=True))
    decisions = table[[k in wanted for k in keys]].reset_index(drop=True)
    records = data.population.records
    equity = np.empty((len(decisions), NUM_COMBOS))
    chosen = np.empty(len(decisions), dtype=np.int64)
    for i, (number, street, action) in enumerate(
        zip(decisions["hand_id"], decisions["street"], decisions["action"], strict=True)
    ):
        equity[i] = strengths(records[number].board_at(int(street)))
        chosen[i] = CODES[action]
    likelihoods: dict[str, FloatArray] = {}
    facing = decisions["facing"].to_numpy() > 0
    allowed = decisions["raise_allowed"].to_numpy() > 0
    for name, models in parametric.items():
        found = np.empty((len(decisions), NUM_COMBOS))
        players = decisions["player"].to_numpy()
        for i in range(len(decisions)):
            model = models[int(players[i])].street(int(decisions["street"].iat[i]))
            found[i] = action_matrix(model, equity[i], bool(facing[i]), bool(allowed[i]))[
                :, chosen[i]
            ]
        likelihoods[name] = found
    for name, likelihood in learned.items():
        found = np.empty((len(decisions), NUM_COMBOS))
        for start in range(0, len(decisions), CHUNK):
            part = slice(start, start + CHUNK)
            full = likelihood.matrix(decisions.iloc[part], equity[part])
            found[part] = full[np.arange(full.shape[0]), :, chosen[part]]
        likelihoods[name] = found
    where: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(zip(decisions["hand_id"], decisions["seat"], strict=True)):
        where.setdefault((int(key[0]), int(key[1])), []).append(i)
    rows = []
    for number, seat in targets:
        record = records[number]
        dead = (*record.hole[1 - seat], *record.board_at(max(a.street for a in record.actions)))
        base = mask_cards(np.ones(NUM_COMBOS), dead)
        truth = combo_index(*record.hole[seat])
        uniform = -np.log(base.sum())
        for name, found in likelihoods.items():
            with np.errstate(divide="ignore"):
                logs = np.log(base) + np.log(found[where[number, seat]]).sum(axis=0)
            peak = float(np.max(logs))
            total = peak + float(np.log(np.sum(np.exp(logs - peak))))
            rows.append((number, seat, record.shown[seat], name, logs[truth] - total - uniform))
    return pd.DataFrame(rows, columns=["hand_id", "seat", "shown", "arm", "gain"])
