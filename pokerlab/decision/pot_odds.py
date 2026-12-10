"""Break-even quantities of a single decision.

Two pot conventions are in common use, so parameter names say which is meant:
``pot`` includes the opponent's bet; ``pot_before_bet`` excludes it. Amounts are in
chips, probabilities in [0, 1], and rake is zero.
"""


def _positive(**amounts: float) -> None:
    for name, value in amounts.items():
        if not value > 0:
            raise ValueError(f"{name} must be positive")


def required_equity(pot: float, call: float) -> float:
    """Break-even equity of a call: C / (P + C), with P including the bet faced."""
    _positive(pot=pot, call=call)
    return call / (pot + call)


def pot_odds(pot: float, call: float) -> float:
    """Chips to win per chip called, P / C."""
    _positive(pot=pot, call=call)
    return pot / call


def bluff_catcher_break_even(pot_before_bet: float, bet: float) -> float:
    """Bluff frequency b* = B / (P + 2B) at which calling with a pure bluff-catcher is 0 EV."""
    _positive(pot_before_bet=pot_before_bet, bet=bet)
    return bet / (pot_before_bet + 2 * bet)


def minimum_defence_frequency(pot_before_bet: float, bet: float) -> float:
    """MDF = P / (P + B): the share of hands that must continue to deny a free bluff."""
    _positive(pot_before_bet=pot_before_bet, bet=bet)
    return pot_before_bet / (pot_before_bet + bet)


def fold_equity_needed(
    pot: float, investment: float, called_equity: float = 0.0, final_pot: float = 0.0
) -> float:
    """Fold probability f at which a raise breaks even: f P + (1-f)(e_c T - R) = 0.

    ``pot`` includes any bet faced, ``investment`` is R, ``final_pot`` is T (needed only
    if ``called_equity`` is positive). Returns 0 if the raise already profits when called.
    """
    _positive(pot=pot, investment=investment)
    if not 0.0 <= called_equity <= 1.0:
        raise ValueError("called_equity must be a probability")
    if called_equity > 0 and final_pot < pot + investment:
        raise ValueError("final_pot must include the pot and both contributions")
    called = called_equity * final_pot - investment
    if called >= 0:
        return 0.0
    return -called / (pot - called)
