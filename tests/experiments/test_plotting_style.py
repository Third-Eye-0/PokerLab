"""Tests for the shared Plotly template."""

from collections.abc import Iterator

import plotly.graph_objects as go
import plotly.io as pio
import pytest

from pokerlab.experiments.plotting_style import COLORWAY, TEMPLATE_NAME, register_template


@pytest.fixture(autouse=True)
def restore_default() -> Iterator[None]:
    previous = pio.templates.default
    yield
    pio.templates.default = previous


def test_register_sets_default_and_applies_to_new_figures() -> None:
    assert register_template() == TEMPLATE_NAME
    assert pio.templates.default == TEMPLATE_NAME
    figure = go.Figure()
    assert tuple(figure.layout.template.layout.colorway) == COLORWAY


def test_register_without_default_leaves_default_untouched() -> None:
    pio.templates.default = "plotly"
    register_template(make_default=False)
    register_template(make_default=False)
    assert pio.templates.default == "plotly"
    assert TEMPLATE_NAME in pio.templates


def test_palette_has_no_duplicates() -> None:
    assert len(set(COLORWAY)) == len(COLORWAY)
