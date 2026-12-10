"""AppTest: running the Kuhn solver and the push/fold chart."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from pokerlab.services import jobs
from tests.app.helpers import finish

HOME = Path(__file__).resolve().parents[2] / "app" / "Home.py"


def open_page() -> AppTest:
    app = AppTest.from_file(str(HOME), default_timeout=180).run()
    return app.switch_page("views/strategy_lab.py").run()


def test_running_the_kuhn_solver() -> None:
    app = open_page()
    app.number_input(key="g_iterations").set_value(2000)
    app.button(key="run_solver").click().run()
    assert finish(app, "solver_job").status == "done"
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "2,000"
    comparison = app.dataframe[0].value
    assert "yes" in list(comparison["Value"])
    replies = next(d.value for d in app.dataframe if "Gain available" in d.value)
    assert (replies["Gain available"] >= -1e-12).all()


def test_an_earlier_run_can_be_reopened_and_repeated() -> None:
    app = open_page()
    app.number_input(key="g_iterations").set_value(300)
    app.button(key="run_solver").click().run()
    first = finish(app, "solver_job")
    again = open_page()
    again.selectbox(key="solver_job_past").select(first.job_id).run()
    again.button(key="solver_job_again").click().run()
    second = finish(again, "solver_job")
    assert second.job_id != first.job_id
    assert (second.params, second.seed) == (first.params, first.seed)
    assert first.result is not None
    assert second.result is not None
    assert second.result["exploitability"] == first.result["exploitability"]
    assert jobs.status(first.job_id).status == "done"


def test_push_fold_chart() -> None:
    app = open_page()
    app.button(key="solve_pushfold").click().run()
    assert not app.exception
    assert [m.label for m in app.metric][:2] == ["Small blind pushes", "Big blind calls"]
    assert len(app.get("plotly_chart")) == 2
    assert len(app.latex) == 2  # the formula, and the inputs substituted


def test_rank_axes_are_categorical() -> None:
    """Digit ranks would otherwise make Plotly draw a numeric axis and misplace cells."""
    app = open_page()
    app.button(key="solve_pushfold").click().run()
    for chart in app.get("plotly_chart"):
        layout = json.loads(chart.proto.spec)["layout"]
        assert layout["xaxis"]["type"] == "category"
        assert layout["yaxis"]["type"] == "category"
