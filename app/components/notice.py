"""The responsible-use notice, shown on the page the app opens on and on Overview."""

import streamlit as st

TEXT = (
    "**Responsible use.** PokerLab is an offline analysis and educational tool only. "
    "It must never be used for real-time assistance in live online games, which most "
    "sites prohibit."
)


def show() -> None:
    """Draw the notice as a warning box."""
    st.warning(TEXT, icon=":material/gavel:")
