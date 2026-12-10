"""Shareable state: widget values in the URL and in saved scenarios."""

from collections.abc import Mapping, Sequence

import streamlit as st

from pokerlab.services import scenario_service

PENDING = "pending_scenario"
Choices = Mapping[str, Sequence[object]]


def _encode(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, list | tuple):
        return "|".join(_encode(v) for v in value)
    return str(value)


def _decode(text: str, default: object) -> object:
    if isinstance(default, bool):
        return text == "1"
    if isinstance(default, int):
        return int(text)
    if isinstance(default, float):
        return float(text)
    if isinstance(default, list):
        items = [t for t in text.split("|") if t]
        return [float(t) for t in items] if default and isinstance(default[0], float) else items
    return text


def _valid(value: object, options: Sequence[object]) -> bool:
    if isinstance(value, list):
        return all(v in options for v in value)
    return value in options


def init(page: str, defaults: Mapping[str, object], choices: Choices | None = None) -> None:
    """Give every widget key a value before the widget is drawn: from a scenario being
    opened, else the value it already has, else the URL, else the default. Values that
    cannot be read, or are not among a widget's ``choices``, fall back to the default."""
    pending = st.session_state.get(PENDING)
    opened: Mapping[str, str] = {}
    if pending is not None and pending[0] == page:
        opened = pending[1]
        del st.session_state[PENDING]
    for key, default in defaults.items():
        if key not in opened and key in st.session_state:
            continue
        raw = opened.get(key, st.query_params.get(key))
        value = default
        if raw is not None:
            try:
                value = _decode(raw, default)
            except ValueError:
                value = default
        if choices and key in choices and not _valid(value, choices[key]):
            value = default
        st.session_state[key] = value


def clamp(bounds: Mapping[str, tuple[float, float]]) -> None:
    """Bring numbers typed into a link inside their widget's range: Streamlit would
    otherwise replace a value such as ``y_stack=500`` by the minimum, not the nearest end."""
    for key, (low, high) in bounds.items():
        value = st.session_state.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            st.session_state[key] = type(value)(min(max(value, low), high))


def values(keys: Sequence[str]) -> dict[str, str]:
    """The given widgets' current values, encoded as URL text."""
    return {k: _encode(st.session_state[k]) for k in keys if k in st.session_state}


def share(keys: Sequence[str]) -> None:
    """Write the widgets' values into the URL, so that the address reproduces the page."""
    st.query_params.update(values(keys))


def _save(page: str, keys: Sequence[str]) -> None:
    try:
        scenario_service.save(st.session_state[f"{page}_name"], page, values(keys))
    except ValueError as error:
        st.session_state[f"{page}_message"] = str(error)
    else:
        st.session_state[f"{page}_message"] = "Saved."


def _open(page: str) -> None:
    name = st.session_state.get(f"{page}_saved")
    if name:
        st.session_state[PENDING] = (page, scenario_service.load(name).values)


def scenarios(page: str, keys: Sequence[str]) -> None:
    """Save the current inputs under a name, or open saved ones. Draw it after the inputs."""
    with st.expander("Saved scenarios"):
        left, right = st.columns(2)
        left.text_input("Name", key=f"{page}_name")
        left.button("Save these inputs", key=f"{page}_save", on_click=_save, args=(page, keys))
        names = [s.name for s in scenario_service.list_scenarios(page)]
        right.selectbox("Saved", names, key=f"{page}_saved")
        right.button("Open", key=f"{page}_open", on_click=_open, args=(page,), disabled=not names)
        message = st.session_state.pop(f"{page}_message", None)
        if message:
            st.caption(message)
