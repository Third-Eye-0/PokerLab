"""AppTest for the Tournament page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=180).run()
    return app.switch_page("views/tournament.py").run()


def test_equity_and_all_in() -> None:
    app = open_page()
    app.button(key="analyse_icm").click().run()
    assert not app.exception
    assert not app.error
    assert [m.label for m in app.metric][2] == "Risk premium"
    assert "ICM equity" in app.dataframe[0].value.columns


def test_push_fold() -> None:
    app = open_page()
    app.button(key="solve_icm").click().run()
    assert not app.exception
    assert not app.error
    assert app.success
    assert len(app.get("plotly_chart")) == 4


def test_bad_input_is_reported() -> None:
    app = open_page()
    app.text_input(key="t_stacks").set_value("a, b")
    app.button(key="analyse_icm").click().run()
    assert not app.exception
    assert app.error
