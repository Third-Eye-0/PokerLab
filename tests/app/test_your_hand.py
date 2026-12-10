"""AppTest: the guided "Your hand" page, from clicking cards to every section."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from pokerlab.services import spot_service as spots

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"


def open_page() -> AppTest:
    return AppTest.from_file(str(HOME), default_timeout=240).run()


def click(app: AppTest, card: str) -> AppTest:
    return app.button(key=f"y_target_{card}").click().run()


def test_page_waits_for_two_cards() -> None:
    app = open_page()
    assert not app.exception
    assert "Pick two cards" in app.info[0].value
    app = click(app, "As")
    assert "Pick two cards" in app.info[0].value


def test_clicking_cards_fills_hand_then_board() -> None:
    app = open_page()
    for card in ("As", "Ks", "Js", "Ts", "2h"):
        app = click(app, card)
    assert not app.exception
    assert not app.error
    assert app.session_state["y_hand"] == "As Ks"
    assert app.session_state["y_board"] == "Js Ts 2h"
    headers = [h.value for h in app.subheader]
    assert headers == [
        "Your chances",
        "What the next card does",
        "The hand you end with",
        "If they bet",
        "With more or fewer opponents",
        "Go further",
    ]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Equity"].endswith("%")
    assert any("breaks even with **30.0%** equity" in m.value for m in app.markdown)


def test_clicking_a_chosen_card_takes_it_back() -> None:
    app = open_page()
    for card in ("As", "Ks", "Js", "Ts", "2h"):
        app = click(app, card)
    app = click(app, "Ts")
    assert app.session_state["y_board"] == "Js 2h"
    assert "Pick the rest of the flop" in app.info[0].value
    app = app.button(key="y_target_clear").click().run()
    assert app.session_state["y_hand"] == ""
    assert app.session_state["y_board"] == ""


def test_preflop_shows_push_or_fold_and_a_raise() -> None:
    app = open_page()
    app = click(app, "7h")
    app = click(app, "7d")
    assert not app.exception
    headers = [h.value for h in app.subheader]
    assert "Short stack: push or fold?" in headers
    assert "If they raise" in headers
    assert "What the next card does" not in headers


def test_a_bad_custom_range_is_explained() -> None:
    app = open_page()
    app = click(app, "As")
    app = click(app, "Ks")
    app.selectbox(key="y_holding").select("custom range").run()
    app.text_input(key="y_custom").input("ZZ+").run()
    assert not app.exception
    assert "invalid hand class" in app.error[0].value


def test_a_range_too_narrow_for_six_opponents_stops_the_chart() -> None:
    app = open_page()
    for card in ("As", "Ks", "Js", "Ts", "2h"):
        app = click(app, card)
    app.selectbox(key="y_holding").select("custom range").run()
    app.text_input(key="y_custom").input("QQ+, AK").run()
    assert not app.exception
    assert not app.error
    assert any("Stops at 5" in c.value for c in app.caption)


def test_four_colour_deck_labels() -> None:
    app = open_page()
    app.toggle(key="four_colour").set_value(True).run()
    app = click(app, "Ac")
    assert not app.exception
    assert app.button(key="y_target_Ac").label == ":green[A♣]"
    assert app.button(key="y_target_Kd").label == ":blue[K♦]"
    assert app.button(key="y_target_Ks").label == "K♠"


def test_cards_typed_into_a_link_without_spaces_are_read() -> None:
    """A shared link written by hand as ?y_hand=AsKs&y_board=JsTs2h opens the analysis."""
    app = AppTest.from_file(str(HOME), default_timeout=240)
    app.query_params["y_hand"] = "AsKs"
    app.query_params["y_board"] = "JsTs2h"
    app = app.run()
    assert not app.exception
    assert app.session_state["y_hand"] == "As Ks"
    assert app.session_state["y_board"] == "Js Ts 2h"
    assert not any("Pick two cards" in info.value for info in app.info)
    assert [m.value for m in app.metric][:4] == ["75.3%", "0.9%", "23.8%", "75.7%"]


def test_out_of_range_numbers_in_a_link_go_to_the_nearest_end() -> None:
    """?y_opponents=99&y_stack=500 gives 8 opponents and the largest stack, not the minimum."""
    app = AppTest.from_file(str(HOME), default_timeout=240)
    app.query_params.update({"y_hand": "As Ks", "y_opponents": "99", "y_stack": "500"})
    app = app.run()
    assert not app.exception
    assert app.session_state["y_opponents"] == 8
    assert app.session_state["y_stack"] == spots.SHORT_STACK
