"""AppTest for the Hand Analyzer page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"
# Generous: on an empty Numba cache the first run compiles the kernels.
TIMEOUT = 180


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    return app.switch_page("views/hand_analyzer.py").run()


def test_default_spot_computes() -> None:
    app = open_page()
    app.button(key="compute").click().run()
    assert not app.exception
    assert not app.error
    assert [m.label for m in app.metric] == ["Hero equity (exact)", "Win", "Tie", "Loss"]
    assert app.metric[0].value.endswith("%")
    assert len(app.dataframe[0].value) == 2
    assert len(app.dataframe[1].value) == 16  # outs
    assert len(app.get("plotly_chart")) == 5  # table, equity bars and three breakdowns
    assert any("Cases: 990" in c.value for c in app.caption)
    assert len(app.latex) == 2


def test_invalid_input_shows_error() -> None:
    app = open_page()
    app.text_input(key="hand").input("AsAs")
    app.button(key="compute").click().run()
    assert not app.exception
    assert "duplicate" in app.error[0].value


def test_above_budget_shows_monte_carlo_details() -> None:
    app = open_page()
    app.number_input(key="budget").set_value(0)
    app.number_input(key="samples").set_value(5000)
    app.checkbox(key="breakdown").uncheck()
    app.button(key="compute").click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Hero equity (estimate)"
    assert any("95% Wilson interval for hero equity" in m.value for m in app.markdown)
    assert "±" not in app.metric[0].value
    caption = " ".join(c.value for c in app.caption)
    assert "N = 5,000, seed = 20261205" in caption
    table = app.dataframe[0].value
    assert " to " in table["95% Wilson"][0]


def test_actions_update_the_opponents_range() -> None:
    app = open_page()
    app.text_area(key="opponents").input("22+, A2s+, KTs+, ATo+")
    app.selectbox(key="act_preflop").select("raise")
    app.selectbox(key="act_flop").select("bet")
    app.checkbox(key="decide").check()
    app.button(key="compute").click().run()
    assert not app.exception
    assert not app.error
    assert any("after the entered actions" in c.value for c in app.caption)
    assert app.metric[0].value.endswith("%")
    assert "Best action" in [m.label for m in app.metric]
