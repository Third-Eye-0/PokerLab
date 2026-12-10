"""The migrations build exactly the schema the models describe."""

from pathlib import Path

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from pokerlab.db.models import Base
from pokerlab.db.session import make_engine, upgrade, url_of

SPECIFIED = {
    "players": {"id", "name", "site", "created_at"},
    "hands": {"id", "site_hand_id", "played_at", "game_type", "stakes", "button_seat",
              "source_file"},
    "hand_players": {"hand_id", "player_id", "seat", "position", "start_stack", "hole_cards",
                     "net_result"},
    "actions": {"hand_id", "seq", "street", "player_id", "action", "amount", "pot_before"},
    "boards": {"hand_id", "flop", "turn", "river"},
    "player_stats": {"player_id", "stat_name", "alpha", "beta", "updated_at"},
    "scenarios": {"id", "name", "payload", "created_at"},
    "jobs": {"id", "kind", "status", "params", "progress", "result", "seed", "started_at",
             "finished_at"},
    "solver_runs": {"id", "game", "variant", "iterations", "exploitability_curve", "strategy"},
    "ml_models": {"id", "model_type", "features", "metrics", "artifact_path"},
    "experiment_runs": {"id", "experiment_id", "params", "seed", "results", "figures_path",
                        "git_commit"},
}  # fmt: skip
"""The tables of the application's database."""


def differences(url: str) -> list[object]:
    engine = make_engine(url)
    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        found = list(compare_metadata(context, Base.metadata))
    engine.dispose()
    return found


def test_the_second_revision_keeps_existing_rows(tmp_path: Path) -> None:
    from alembic import command
    from sqlalchemy import text

    from pokerlab.db.session import configuration

    url = url_of(tmp_path / "y.db")
    upgrade(url, "0001")
    engine = make_engine(url)
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO players VALUES (1, 'a', 's', '2026-01-01')"))
        connection.execute(
            text(
                "INSERT INTO hands VALUES (1, 's', '1', '2026-01-01', 'cash', '1/2', 1, 'f',"
                " 1, 2, 't', 4, 0)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO hand_players (hand_id, player_id, seat, position, start_stack,"
                " net_result, order_index, posted, shown)"
                " VALUES (1, 1, 1, 'BTN', 10, 0, 0, 1, 0)"
            )
        )
    upgrade(url, "0002")
    command.downgrade(configuration(url), "0001")
    upgrade(url)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT dealt FROM hand_players")).scalar() == 0
    engine.dispose()
    assert differences(url) == []


def test_upgrade_matches_the_models_and_reverses(tmp_path: Path) -> None:
    url = url_of(tmp_path / "x.db")
    upgrade(url)
    assert differences(url) == []
    engine = make_engine(url)
    inspector = inspect(engine)
    for table, columns in SPECIFIED.items():
        assert columns <= {c["name"] for c in inspector.get_columns(table)}, table
    engine.dispose()
    from alembic import command

    from pokerlab.db.session import configuration

    command.downgrade(configuration(url), "base")
    engine = make_engine(url)
    assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    engine.dispose()
    upgrade(url)
    assert differences(url) == []
