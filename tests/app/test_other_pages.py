"""AppTests: every page runs; hand import and review, experiments, scenarios, reference."""

from pathlib import Path
from urllib.parse import unquote

import pytest
from streamlit.testing.v1 import AppTest

from pokerlab.services import hands_service, scenario_service
from tests.app.helpers import finish

APP = Path(__file__).resolve().parents[2] / "app"
HOME = APP / "Home.py"
PAGES = sorted(p.name for p in (APP / "views").glob("*.py"))
TIMEOUT = 240


def open_page(page: str) -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    return app.switch_page(f"views/{page}").run()


def test_every_page_exists() -> None:
    assert len(PAGES) == 14  # 13 analysis pages and the guided "Your hand" page


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs(database: Path, page: str) -> None:
    app = open_page(page)
    assert not app.exception
    assert not app.error
    assert len(app.title) == 1


def test_importing_and_reviewing_a_history(database: Path) -> None:
    app = open_page("hand_review.py")
    app.button(key="h_sample").click().run()
    assert not app.exception
    assert not app.error
    assert "60 hands imported" in app.success[0].value
    flop = next(h for h in hands_service.list_hands() if h.board and h.showdown)
    app.selectbox(key="h_hand").select(flop.hand_id).run()
    step = app.slider(key=f"h_step_{flop.hand_id}")
    step.set_value(step.max).run()
    assert not app.exception
    assert any(m.value.startswith("Result:") for m in app.markdown)
    app.button(key="h_review").click().run()
    assert not app.exception
    assert not app.error
    assert [m.label for m in app.metric][:2] == ["Reviewed player", "Total EV loss (bb)"]
    assert any("EV loss" in m.value for m in app.markdown)
    app.text_input(key=f"h_note_{flop.hand_id}").input("look at the river")
    app.button(key="h_add_note").click().run()
    assert hands_service.get_hand(flop.hand_id).notes == ("look at the river",)


def test_uploading_a_history_and_reviewing_it(database: Path) -> None:
    app = open_page("hand_review.py")
    text = (Path(__file__).resolve().parents[1] / "ml" / "fixtures" / "side_pot.txt").read_bytes()
    app.file_uploader(key="h_files").set_value([("side_pot.txt", text, "text/plain")])
    app.button(key="h_import").click().run()
    assert not app.exception
    assert not app.error
    assert "1 hands imported" in app.success[0].value
    names = [p.name for p in hands_service.players()]
    assert "Clara" not in names  # screen names are hashed
    app.button(key="h_review").click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Reviewed player"
    assert app.metric[0].value in names


def test_import_without_a_file(database: Path) -> None:
    app = open_page("hand_review.py")
    app.button(key="h_import").click().run()
    assert "Choose" in app.error[0].value


def test_running_an_experiment(database: Path) -> None:
    app = open_page("experiments.py")
    app.selectbox(key="x_id").select("E4.3")
    app.button(key="run_experiment").click().run()
    assert finish(app, "experiment_job").status == "done"
    assert not app.exception
    assert not app.error
    assert app.get("download_button")
    assert app.get("image")


def test_reference_search() -> None:
    app = open_page("reference.py")
    app.text_input(key="ref_query").input("kelly").run()
    assert app.subheader[0].value == "Kelly fraction"
    app.text_input(key="ref_query").input("zzz").run()
    assert app.info


def test_url_parameters_set_the_inputs() -> None:
    app = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    app.switch_page("views/what_if.py")
    app.query_params["w_bluff"] = "0.9"
    app.query_params["w_fold"] = "0.0"
    app.query_params["w_utility"] = "nonsense"
    app.run()
    assert not app.exception
    assert app.slider(key="w_bluff").value == 0.9
    assert app.selectbox(key="w_utility").value == "risk neutral"
    assert app.metric[0].value == "call"


def test_saving_comparing_and_reopening_scenarios(database: Path) -> None:
    app = open_page("what_if.py")
    app.text_input(key="whatif_name").input("small bluff")
    app.button(key="whatif_save").click().run()
    app.slider(key="w_bluff").set_value(0.9)
    app.slider(key="w_fold").set_value(0.0)
    app.text_input(key="whatif_name").input("big bluff")
    app.button(key="whatif_save").click().run()
    app.multiselect(key="w_compare").set_value(["small bluff", "big bluff"]).run()
    assert not app.exception
    table = next(d.value for d in app.dataframe if "Scenario" in d.value)
    assert list(table["Best"])[1] == "call"
    app.selectbox(key="whatif_saved").select("small bluff").run()
    app.button(key="whatif_open").click().run()
    assert app.slider(key="w_bluff").value == 0.25
    home = open_page("home.py")
    assert home.metric[1].value == "2"
    home.selectbox(key="home_scenario").select("small bluff").run()
    home.button(key="home_delete").click().run()
    assert [s.name for s in scenario_service.list_scenarios()] == ["big bluff"]
    home.button(key="home_open").click().run()
    assert not home.exception
    assert home.slider(key="w_bluff").value == 0.9


def drawn_cards(four_colour: bool) -> str:
    app = open_page("hand_analyzer.py")
    app.session_state["four_colour"] = four_colour
    app.text_input(key="hand").input("AcKd")
    app.button(key="compute").click().run()
    assert not app.exception
    body = " ".join(h.proto.body for h in app.get("html"))
    assert body.count('<img src="data:image/svg+xml') == 5  # two hole cards and a flop
    return unquote(body)


def test_four_colour_deck() -> None:
    entry = AppTest.from_file(str(HOME), default_timeout=TIMEOUT).run()
    assert entry.toggle(key="four_colour").value is False
    assert "#0A7A33" not in drawn_cards(False)
    coloured = drawn_cards(True)
    assert "#0A7A33" in coloured  # clubs green
    assert "#0055B8" in coloured  # diamonds blue


def test_picking_cards_from_the_grid() -> None:
    app = open_page("hand_analyzer.py")
    app.button(key="pick_hand_As").click().run()  # remove the ace
    app.button(key="pick_hand_Ah").click().run()
    assert app.text_input(key="hand").value == "Ks Ah"
    assert app.button(key="pick_board_Ah").disabled
