"""AppTest: running a bankroll simulation and solving the stake policy."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=180).run()
    return app.switch_page("views/bankroll.py").run()


def test_bankroll_simulation() -> None:
    app = open_page()
    app.number_input(key="b_hands").set_value(5000)
    app.number_input(key="b_paths").set_value(300)
    app.button(key="analyse").click().run()
    assert not app.exception
    assert not app.error
    assert [m.label for m in app.metric] == [
        "Ruin, diffusion",
        "Ruin, Lundberg bound",
        "Ruin, simulated walk",
    ]
    assert len(app.get("plotly_chart")) == 4
    rows = app.dataframe[0].value
    quantities = dict(zip(rows["Quantity"], rows["Value"], strict=True))
    assert "%" in quantities["Ruin before the target, formula"]
    assert "SE" in quantities["Ruin before the target, simulated walk"]


def test_stake_policy() -> None:
    app = open_page()
    app.number_input(key="s_periods").set_value(10)
    app.number_input(key="s_draws").set_value(20)
    app.button(key="solve_stakes").click().run()
    assert not app.exception
    assert next(iter(app.dataframe[0].value["Policy"])) == "optimal"
    assert len(app.get("plotly_chart")) == 3  # policy, its credible band and probabilities


def test_bad_results_are_reported() -> None:
    app = open_page()
    app.text_area(key="b_results").input("one two")
    app.button(key="analyse").click().run()
    assert not app.exception
    assert app.error[0].value == "per-hand results must be numbers; 'one' is not"
