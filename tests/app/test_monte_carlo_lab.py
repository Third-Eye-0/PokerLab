"""AppTest for the Monte Carlo Lab page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"
TIMEOUT = 180


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    return app.switch_page("views/monte_carlo_lab.py").run()


def test_runs_all_estimators_against_exact() -> None:
    app = open_page()
    app.button(key="run_mc").click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Exact hero equity"
    assert app.metric[0].value == "46.9228%"
    table = app.dataframe[0].value
    assert len(table) == 8
    assert table["Estimate (%)"].notna().all()
    assert len(app.get("plotly_chart")) == 1
    assert len(app.latex) == 17
    assert (table["Wilson low (%)"] < table["Estimate (%)"]).all()
    assert (table["Wilson high (%)"] > table["Estimate (%)"]).all()


def test_no_methods_is_an_error() -> None:
    app = open_page()
    app.multiselect(key="mc_methods").set_value([])
    app.button(key="run_mc").click().run()
    assert not app.exception
    assert "choose methods" in app.error[0].value


def test_error_and_coverage_study() -> None:
    app = open_page()
    app.multiselect(key="mc_methods").set_value(["plain", "conditional"])
    app.select_slider(key="mc_largest").set_value(4_000)
    app.number_input(key="mc_replicates").set_value(20)
    app.button(key="run_study").click().run()
    assert not app.exception
    assert not app.error
    assert len(app.get("plotly_chart")) == 2
