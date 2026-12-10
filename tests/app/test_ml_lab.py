"""AppTest for the ML Lab page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.app.helpers import finish

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=240).run()
    return app.switch_page("views/ml_lab.py").run()


def small(app: AppTest) -> None:
    app.number_input(key="ml_hands").set_value(1500)
    app.number_input(key="ml_players").set_value(8)
    app.multiselect(key="ml_models").set_value(["logistic regression", "population model"])


def test_train() -> None:
    app = open_page()
    small(app)
    app.button(key="train").click().run()
    assert finish(app, "ml_job").status == "done"
    assert not app.exception
    assert not app.error
    assert "Log loss" in app.dataframe[0].value.columns
    assert len(app.get("plotly_chart")) == 2


def test_learning_curves() -> None:
    app = open_page()
    small(app)
    app.button(key="learning").click().run()
    assert finish(app, "ml_curve_job").status == "done"
    assert not app.exception
    assert not app.error
    assert len(app.get("plotly_chart")) == 2
    assert app.dataframe[0].value["training_hands"].nunique() == 3


def test_missing_input_is_reported() -> None:
    app = open_page()
    app.multiselect(key="ml_models").set_value([])
    app.button(key="train").click().run()
    assert app.error
    app.button(key="ml_files").click().run()
    assert any("file" in e.value for e in app.error)
