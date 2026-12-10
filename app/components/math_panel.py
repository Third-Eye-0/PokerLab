"""The "Show the math" panel: method, formulas, inputs substituted."""

from collections.abc import Sequence

import streamlit as st


def show(
    method: str,
    formulas: Sequence[str],
    substituted: Sequence[str] = (),
    *,
    title: str = "Formulas and method",
) -> None:
    """An expander with the method, the LaTeX ``formulas`` and the same formulas with the
    numbers of this result."""
    with st.expander(title, expanded=True):
        st.markdown(f"**Method.** {method}")
        for formula in formulas:
            st.latex(formula)
        if substituted:
            st.markdown("**With these inputs**")
            for line in substituted:
                st.latex(line)
