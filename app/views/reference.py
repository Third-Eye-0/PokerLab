"""Reference: a searchable glossary of the formulas used."""

import streamlit as st

from pokerlab.services import reference_service

st.title("Reference")
left, right = st.columns(2)
query = left.text_input("Search", key="ref_query")
topic = right.selectbox("Topic", ("all topics", *reference_service.topics()), key="ref_topic")
found = reference_service.search(query, None if topic == "all topics" else topic)
st.caption(f"{len(found)} entries")
if not found:
    st.info("Nothing matches. Try one word.")
for entry in found:
    st.subheader(entry.term)
    st.latex(entry.formula)
    st.markdown(f"{entry.definition} *{entry.topic}.*")
