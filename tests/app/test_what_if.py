"""AppTest for the What-if page and the Hand Analyzer's decision tab."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"
TIMEOUT = 180


def open_page(page: str) -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    return app.switch_page(f"views/{page}.py").run()


def test_what_if_updates_with_the_sliders() -> None:
    app = open_page("what_if")
    assert not app.exception
    assert app.metric[1].value == "22.22%"
    assert len(app.get("plotly_chart")) == 3
    assert len(app.latex) == 7  # four formulas and three with the inputs substituted
    app.slider(key="w_bluff").set_value(0.9)
    app.slider(key="w_fold").set_value(0.0)
    app.run()
    assert app.metric[0].value == "call"


def test_what_if_reports_ruinous_utility() -> None:
    app = open_page("what_if")
    app.selectbox(key="w_utility").set_value("log").run()
    app.number_input(key="w_bank").set_value(50.0).run()
    assert not app.exception
    assert "undefined" in app.error[0].value


def test_decision_tab() -> None:
    app = open_page("hand_analyzer")
    app.checkbox(key="decide").check()
    app.checkbox(key="breakdown").uncheck()
    app.button(key="compute").click().run()
    assert not app.exception
    assert not app.error
    labels = [m.label for m in app.metric]
    assert "Best action" in labels
    assert "Break-even equity" in labels
    actions = next(
        d.value for d in app.dataframe if "Action" in d.value and "EV (chips)" in d.value
    )
    assert list(actions["EV (chips)"]) == sorted(actions["EV (chips)"], reverse=True)
