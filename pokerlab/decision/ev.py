"""Expected value of calling and raising.

EV is measured in chips relative to folding now, so folding is worth 0 and chips already
in the pot are sunk. ``pot`` includes the opponent's bet.
"""

from pokerlab.core.game_state import NO_RAKE, Rake


def _probability(**values: float) -> None:
    for name, value in values.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be a probability")


def ev_call(equity: float, pot: float, call: float, rake: Rake = NO_RAKE) -> float:
    """EV(call) = e (P + C - rake) - C, which is e (P + C) - C without rake."""
    _probability(equity=equity)
    if pot <= 0 or call < 0:
        raise ValueError("need a positive pot and a non-negative call")
    total = pot + call
    return equity * (total - rake.amount(total)) - call


def ev_raise(
    fold_probability: float,
    pot: float,
    called_equity: float,
    final_pot: float,
    investment: float,
    *,
    to_call: float = 0.0,
    rake: Rake = NO_RAKE,
) -> float:
    """EV(raise) = f P + (1 - f)(e_c T - R).

    ``investment`` R is everything hero puts in now, including the ``to_call`` part;
    ``final_pot`` T is the pot after the opponent calls. With rake, an uncontested pot is
    raked on the matched chips only, P + to_call.
    """
    _probability(fold_probability=fold_probability, called_equity=called_equity)
    if pot <= 0 or investment < to_call or to_call < 0 or final_pot < pot + investment:
        raise ValueError("inconsistent pot, investment and final pot")
    uncontested = pot - rake.amount(pot + to_call)
    called = called_equity * (final_pot - rake.amount(final_pot)) - investment
    return fold_probability * uncontested + (1 - fold_probability) * called
