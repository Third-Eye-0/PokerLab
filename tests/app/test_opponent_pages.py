"""AppTests for the Range Lab and Opponent Profiles pages."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"
TIMEOUT = 180


def open_page(page: str) -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    return app.switch_page(f"views/{page}.py").run()


def test_range_lab() -> None:
    app = open_page("range_lab")
    app.button(key="update").click().run()
    assert not app.exception
    assert not app.error
    assert next(iter(app.dataframe[0].value["After"])) == "prior"
    assert len(app.get("plotly_chart")) == 2  # the edited range and one update step
    app.slider(key="range_step").set_value(0).run()
    assert not app.exception


def test_editing_a_range() -> None:
    app = open_page("range_lab")
    app.text_area(key="range_a").input("AA").run()
    assert app.metric[0].value == "6"
    app.button(key="range_a_cell_0_1").click().run()  # add AKs
    assert not app.exception
    assert app.text_area(key="range_a").value == "AA, AKs"
    assert app.metric[0].value == "10"
    app.text_input(key="range_dead").input("As").run()
    assert app.metric[0].value == "6"  # three aces pairs and three suited hands remain
    assert app.metric[1].value == "4"
    app.text_input(key="range_dead").input("")
    app.slider(key="range_percent").set_value(10.0)
    app.button(key="use_percent").click().run()
    assert app.metric[2].value.startswith("10.")
    app.button(key="use_preset").click().run()
    assert not app.exception
    assert not app.error


def test_range_against_range() -> None:
    app = open_page("range_lab")
    app.text_input(key="range_board").input("Ks 8h 3d 2c")
    app.button(key="compare").click().run()
    assert not app.exception
    assert not app.error
    assert "Equity of range A" in [m.label for m in app.metric]


def test_range_lab_rejects_bad_input() -> None:
    app = open_page("range_lab")
    app.text_input(key="r_prior").input("nonsense")
    app.button(key="update").click().run()
    assert not app.exception
    assert app.error


def test_opponent_profiles() -> None:
    app = open_page("opponent_profiles")
    app.number_input(key="o_players").set_value(8)
    app.number_input(key="o_hands").set_value(150)
    app.button(key="build").click().run()
    assert not app.exception
    assert not app.error
    stats = app.dataframe[0].value
    assert stats["90% credible interval"].str.contains(" to ").all()
    assert len(app.get("plotly_chart")) == 4
    app.selectbox(key="o_density").select("pfr").run()
    assert not app.exception
