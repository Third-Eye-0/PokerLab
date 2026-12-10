"""SQLAlchemy 2.0 models of the application's database tables.

Columns marked *added* go beyond the minimal schema: without them a
stored hand cannot be reconstructed, since what was posted, shown or owed cannot be
inferred from the rest.
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, MetaData, UniqueConstraint, false
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

_NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def now() -> datetime:
    """Current UTC time without zone information, as SQLite stores it."""
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Declarative base with a naming convention for constraints."""

    metadata = MetaData(naming_convention=_NAMING)
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}  # noqa: RUF012


class Player(Base):
    """A player, unique per site and name (imported names are stored as hashes)."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("site", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    site: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)


class Hand(Base):
    """A hand: site, hand id, time, game, stakes, pot and rake."""

    __tablename__ = "hands"
    __table_args__ = (UniqueConstraint("site", "site_hand_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    site: Mapped[str]  # added
    site_hand_id: Mapped[str]
    played_at: Mapped[datetime] = mapped_column(index=True)
    game_type: Mapped[str]
    stakes: Mapped[str]
    button_seat: Mapped[int]
    source_file: Mapped[str]
    small_blind: Mapped[float]  # added
    big_blind: Mapped[float]  # added
    table_name: Mapped[str]  # added
    total_pot: Mapped[float]  # added
    rake: Mapped[float]  # added

    players: Mapped[list["HandPlayer"]] = relationship(
        cascade="all, delete-orphan", order_by="HandPlayer.order_index"
    )
    actions: Mapped[list["Action"]] = relationship(
        cascade="all, delete-orphan", order_by="Action.seq"
    )
    board: Mapped["Board | None"] = relationship(cascade="all, delete-orphan")
    notes: Mapped[list["Note"]] = relationship(cascade="all, delete-orphan", order_by="Note.id")


class HandPlayer(Base):
    """A player's seat, position, stack, cards and result in one hand."""

    __tablename__ = "hand_players"

    hand_id: Mapped[int] = mapped_column(ForeignKey("hands.id"), primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), primary_key=True, index=True)
    seat: Mapped[int]
    position: Mapped[str]
    start_stack: Mapped[float]
    hole_cards: Mapped[str | None]
    net_result: Mapped[float]
    order_index: Mapped[int]  # added: clockwise from the button
    posted: Mapped[float]  # added
    shown: Mapped[bool]  # added
    dealt: Mapped[bool] = mapped_column(server_default=false())  # added (revision 0002)

    player: Mapped[Player] = relationship()


class Action(Base):
    """One action of a hand, in order."""

    __tablename__ = "actions"

    hand_id: Mapped[int] = mapped_column(ForeignKey("hands.id"), primary_key=True)
    seq: Mapped[int] = mapped_column(primary_key=True)
    street: Mapped[int]
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"))
    action: Mapped[str]
    amount: Mapped[float]
    pot_before: Mapped[float]
    to_call: Mapped[float]  # added
    raise_allowed: Mapped[bool]  # added
    all_in: Mapped[bool]  # added


class Board(Base):
    """The board of a hand."""

    __tablename__ = "boards"

    hand_id: Mapped[int] = mapped_column(ForeignKey("hands.id"), primary_key=True)
    flop: Mapped[str]
    turn: Mapped[str | None]
    river: Mapped[str | None]


class Note(Base):
    """Added: the notes of the Hand Review page."""

    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    hand_id: Mapped[int] = mapped_column(ForeignKey("hands.id"), index=True)
    text: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)


class PlayerStat(Base):
    """The posterior Beta(alpha, beta) of one frequency of one player."""

    __tablename__ = "player_stats"

    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), primary_key=True)
    stat_name: Mapped[str] = mapped_column(primary_key=True)
    alpha: Mapped[float]
    beta: Mapped[float]
    successes: Mapped[int]  # added
    trials: Mapped[int]  # added
    updated_at: Mapped[datetime] = mapped_column(default=now)


class Scenario(Base):
    """A saved set of page inputs."""

    __tablename__ = "scenarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    payload: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(default=now)


class Job(Base):
    """A background job: kind, status, parameters, progress and result."""

    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str]
    status: Mapped[str] = mapped_column(index=True)
    params: Mapped[dict[str, Any]]
    progress: Mapped[float] = mapped_column(default=0.0)
    result: Mapped[dict[str, Any] | None]
    seed: Mapped[int | None]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = mapped_column(default=now)  # added
    cancel_requested: Mapped[bool] = mapped_column(default=False)  # added
    message: Mapped[str] = mapped_column(default="")  # added
    error: Mapped[str | None]  # added


class SolverRun(Base):
    """A stored equilibrium computation and its convergence curve."""

    __tablename__ = "solver_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    game: Mapped[str]
    variant: Mapped[str]
    iterations: Mapped[int]
    exploitability_curve: Mapped[list[Any]]
    strategy: Mapped[list[Any]]
    seed: Mapped[int]  # added
    details: Mapped[dict[str, Any]]  # added: stopped flag and linear-programme comparison
    created_at: Mapped[datetime] = mapped_column(default=now)  # added


class MLModel(Base):
    """A trained action predictor's metadata and metrics."""

    __tablename__ = "ml_models"

    id: Mapped[str] = mapped_column(primary_key=True)
    model_type: Mapped[str]
    features: Mapped[str]
    metrics: Mapped[dict[str, Any]]
    artifact_path: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=now)  # added


class ExperimentRun(Base):
    """A stored experiment run: parameters, seed, summary and output folder."""

    __tablename__ = "experiment_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[str] = mapped_column(index=True)
    params: Mapped[dict[str, Any]]
    seed: Mapped[int]
    results: Mapped[dict[str, Any]]
    figures_path: Mapped[str]
    git_commit: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)  # added
