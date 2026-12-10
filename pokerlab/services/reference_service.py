"""Glossary of the formulas and terms used in PokerLab (the Reference page)."""

from dataclasses import dataclass
from typing import Final

__all__ = ["ENTRIES", "Entry", "search", "topics"]


@dataclass(frozen=True)
class Entry:
    """A term, its LaTeX formula and a one-sentence definition."""

    topic: str
    term: str
    formula: str
    definition: str


_COMBINATORICS: Final = "Cards and probability"
_SIMULATION: Final = "Monte Carlo"
_OPPONENT: Final = "Opponent modelling"
_DECISION: Final = "Decisions and risk"
_BANKROLL: Final = "Bankroll"
_GAMES: Final = "Game theory"
_ICM: Final = "Tournaments"
_ML: Final = "Machine learning"

ENTRIES: Final[tuple[Entry, ...]] = (
    Entry(
        _COMBINATORICS,
        "Starting hands",
        r"\binom{52}{2}=1326",
        "Number of two-card holdings; they fall into 169 classes up to suits.",
    ),
    Entry(
        _COMBINATORICS,
        "Equity",
        r"E=P(\text{win})+\sum_{k\ge2}\tfrac1k P(\text{tie among }k)",
        "Expected share of the pot if no more money goes in.",
    ),
    Entry(
        _COMBINATORICS,
        "Runouts",
        r"\binom{48}{5}=1{,}712{,}304",
        "Boards that can follow two known hole-card pairs before the flop.",
    ),
    Entry(
        _SIMULATION,
        "Standard error",
        r"\mathrm{SE}=\hat\sigma/\sqrt N",
        "Standard deviation of a Monte Carlo mean of N independent samples.",
    ),
    Entry(
        _SIMULATION,
        "Wilson interval",
        r"\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}}}"
        r"{1+z^2/n}",
        "Score interval for a proportion; better coverage than the Wald interval.",
    ),
    Entry(
        _SIMULATION,
        "Conditional Monte Carlo",
        r"\mathrm{Var}(\mathbb E[X\mid Z])\le\mathrm{Var}(X)",
        "Replacing a sample by its conditional expectation never raises the variance.",
    ),
    Entry(
        _SIMULATION,
        "Control variate",
        r"\bar X-c^*(\bar Y-\mathbb E[Y]),\ "
        r"c^*=\frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(Y)}",
        "Correction by a correlated quantity of known mean.",
    ),
    Entry(
        _SIMULATION,
        "Effective sample size",
        r"\mathrm{ESS}=(\sum w_i)^2/\sum w_i^2",
        "Number of equally weighted samples matching a weighted sample.",
    ),
    Entry(
        _SIMULATION,
        "Randomised quasi-Monte Carlo",
        r"\mathrm{SE}=\mathrm{sd}(\hat p_1,\dots,\hat p_R)/\sqrt R",
        "Error estimate from independently scrambled Sobol point sets.",
    ),
    Entry(
        _OPPONENT,
        "Range update",
        r"\pi_{t+1}(h)\propto P(a_t\mid h,s_t)\,\pi_t(h)",
        "Bayes' rule over the 1,326 combos after an observed action.",
    ),
    Entry(
        _OPPONENT,
        "Beta-Binomial posterior",
        r"p\mid k,n\sim\mathrm{Beta}(\alpha+k,\beta+n-k)",
        "Posterior of an action frequency after k occurrences in n chances.",
    ),
    Entry(
        _OPPONENT,
        "Shrinkage",
        r"\mathbb E[p]=w\,\tfrac kn+(1-w)\tfrac\alpha{\alpha+\beta},\ "
        r"w=\tfrac n{n+\alpha+\beta}",
        "The posterior mean pulls a raw frequency towards the population.",
    ),
    Entry(
        _OPPONENT,
        "VPIP and PFR",
        r"\mathrm{VPIP}\ge\mathrm{PFR}",
        "Shares of hands with money voluntarily put in, and raised, before the flop.",
    ),
    Entry(
        _OPPONENT,
        "Changepoint probability",
        r"P(r_t=0\mid x_{1:t})",
        "Bayesian online detection of a change in a player's behaviour.",
    ),
    Entry(
        _DECISION,
        "Pot odds and required equity",
        r"e^*=\frac{C}{P+C}",
        "Equity needed to call C into a pot P that already holds the bet.",
    ),
    Entry(
        _DECISION,
        "Folds needed to bluff",
        r"f^*=\frac{B}{P+B}",
        "Fold frequency at which a bet B with no equity breaks even.",
    ),
    Entry(
        _DECISION,
        "Backward induction",
        r"V(n)=\max_a V(na)\ \text{or}\ \sum_a P(a\mid n)V(na)",
        "Value of a game tree from the leaves upwards.",
    ),
    Entry(
        _DECISION,
        "CRRA utility",
        r"u_\gamma(W)=\frac{W^{1-\gamma}-1}{1-\gamma},\ u_1=\ln W",
        "Constant relative risk aversion with coefficient gamma.",
    ),
    Entry(
        _DECISION,
        "Certainty equivalent",
        r"\mathrm{CE}=u^{-1}(\mathbb E[u(W)])",
        "The sure amount valued the same as the gamble.",
    ),
    Entry(
        _DECISION,
        "Expected shortfall",
        r"\mathrm{ES}_\alpha=\mathbb E[X\mid X\le q_\alpha]",
        "Mean outcome in the worst fraction alpha of cases.",
    ),
    Entry(
        _BANKROLL,
        "Ruin probability",
        r"\psi(b)=e^{-2\mu b/\sigma^2}",
        "Probability that a Brownian bankroll with positive drift ever reaches zero.",
    ),
    Entry(
        _BANKROLL,
        "Required bankroll",
        r"b_r=\frac{\sigma^2\ln(1/r)}{2\mu}",
        "Bankroll that makes the ever-ruin probability equal to r.",
    ),
    Entry(
        _BANKROLL,
        "Lundberg exponent",
        r"\mathbb E[e^{-RX}]=1,\ \psi(b)\le e^{-Rb}",
        "Exponential decay rate of ruin for discrete per-hand results.",
    ),
    Entry(
        _BANKROLL,
        "Kelly fraction",
        r"f^*=\mu/\sigma^2",
        "Stake fraction maximising long-run logarithmic growth.",
    ),
    Entry(
        _BANKROLL,
        "Drawdown law",
        r"P(\text{wealth ever falls to }x)=x^{2/c-1}",
        "For betting c times Kelly with continuous resizing.",
    ),
    Entry(
        _BANKROLL,
        "Posterior predictive ruin",
        r"\int\psi(b;\mu)\,p(\mu\mid\text{data})\,d\mu",
        "Ruin probability averaged over uncertainty about the win rate.",
    ),
    Entry(
        _GAMES,
        "Counterfactual regret",
        r"R^T(I,a)=\sum_t\pi_{-i}(I)\,(v(I,a)-v(I))",
        "Regret for not having played a at information set I.",
    ),
    Entry(
        _GAMES,
        "Regret matching",
        r"\sigma^{T+1}(I,a)\propto R^T(I,a)^+",
        "Play in proportion to positive regret.",
    ),
    Entry(
        _GAMES,
        "Exploitability",
        r"\varepsilon=\tfrac12(\max_{\sigma_1'}u_1(\sigma_1',\sigma_2)+"
        r"\max_{\sigma_2'}u_2(\sigma_1,\sigma_2'))",
        "Average gain available to best responses; zero at equilibrium.",
    ),
    Entry(
        _GAMES,
        "Sequence form",
        r"\max_{x,v}f^\top v,\ F^\top v\le A^\top x,\ Ex=e,\ x\ge0",
        "Linear programme for two-player zero-sum games with perfect recall.",
    ),
    Entry(
        _ICM,
        "Malmuth-Harville",
        r"P(i_1,\dots,i_k)=\prod_j\frac{s_{i_j}}{S-\sum_{l<j}s_{i_l}}",
        "Probability of a finishing order under the independent chip model.",
    ),
    Entry(
        _ICM,
        "Bubble factor",
        r"BF=\frac{\$_{fold}-\$_{lose}}{\$_{win}-\$_{fold}}",
        "Prize money risked per unit that can be won in an all-in.",
    ),
    Entry(
        _ICM,
        "Risk premium",
        r"\mathrm{RP}=e_{req}^{ICM}-e_{req}^{chips}",
        "Extra equity a call needs because chips are not money.",
    ),
    Entry(
        _ML,
        "Log loss",
        r"-\frac1N\sum_i\log\hat p_i(a_i)",
        "Mean negative log probability given to the action that occurred.",
    ),
    Entry(
        _ML,
        "Brier score",
        r"\frac1N\sum_{i,c}(\hat p_{ic}-o_{ic})^2",
        "Mean squared error of probability forecasts.",
    ),
    Entry(
        _ML,
        "Murphy decomposition",
        r"\mathrm{Brier}\approx\mathrm{REL}-\mathrm{RES}+\mathrm{UNC}",
        "Calibration error, discrimination and outcome uncertainty.",
    ),
    Entry(
        _ML,
        "Expected calibration error",
        r"\sum_b w_b|\bar o_b-\bar p_b|",
        "Mean gap between forecast and observed frequency over bins.",
    ),
)


def topics() -> tuple[str, ...]:
    """The glossary's topics, in order."""
    return tuple(dict.fromkeys(e.topic for e in ENTRIES))


def search(query: str = "", topic: str | None = None) -> tuple[Entry, ...]:
    """Entries whose term or definition contains every word of ``query``."""
    words = query.lower().split()
    return tuple(
        e
        for e in ENTRIES
        if (topic is None or e.topic == topic)
        and all(w in f"{e.term} {e.definition}".lower() for w in words)
    )
