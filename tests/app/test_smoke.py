"""AppTest smoke test and theme-resolution test for the Streamlit shell."""

from pathlib import Path

import plotly.io as pio
from streamlit import config
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "app" / "Home.py"


def test_home_runs_without_exceptions_and_shows_notice() -> None:
    """The app opens on "Your hand", which carries the responsible-use notice."""
    app = AppTest.from_file(str(HOME), default_timeout=30).run()
    assert not app.exception
    assert [title.value for title in app.title] == ["Your hand"]
    assert any("offline analysis and educational tool" in w.value for w in app.warning)
    overview = app.switch_page("views/home.py").run()
    assert [title.value for title in overview.title] == ["PokerLab"]
    assert any("offline analysis and educational tool" in w.value for w in overview.warning)
    assert pio.templates.default == "pokerlab"


def test_theme_file_is_picked_up_for_the_entry_script() -> None:
    """Streamlit must resolve app/.streamlit/config.toml for ``streamlit run app/Home.py``."""
    paths = [Path(p) for p in _config_files_for(HOME)]
    assert ROOT / "app" / ".streamlit" / "config.toml" in paths


def _config_files_for(script: Path) -> list[str]:
    previous = config._main_script_path
    config._main_script_path = str(script)
    try:
        return config.get_config_files("config.toml")
    finally:
        config._main_script_path = previous


def test_no_folder_that_would_bypass_the_entry_script() -> None:
    """With ``app/pages/`` a first request for a page URL runs the page file alone, without
    navigation, chart style or sidebar. AppTest cannot reproduce that, so the cause is
    ruled out."""
    assert not (ROOT / "app" / "pages").exists()
