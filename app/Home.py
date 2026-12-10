"""PokerLab entry point and navigation router: ``streamlit run app/Home.py``."""

import streamlit as st

from app.components import cards
from pokerlab.services import register_template

PAGES = (
    ("your_hand.py", "Your hand", "back_hand"),
    ("home.py", "Overview", "home"),
    ("hand_analyzer.py", "Hand Analyzer", "playing_cards"),
    ("range_lab.py", "Range Lab", "grid_on"),
    ("opponent_profiles.py", "Opponent Profiles", "person"),
    ("monte_carlo_lab.py", "Monte Carlo Lab", "casino"),
    ("bankroll.py", "Bankroll and Risk", "savings"),
    ("strategy_lab.py", "Strategy Lab", "psychology"),
    ("tournament.py", "Tournament (ICM)", "trophy"),
    ("hand_review.py", "Hand Review", "history"),
    ("what_if.py", "What-if", "tune"),
    ("ml_lab.py", "ML Lab", "model_training"),
    ("experiments.py", "Experiments", "science"),
    ("reference.py", "Reference", "menu_book"),
)


# The page scripts are in ``views/``: Streamlit treats a folder named ``pages/`` as an old-style
# multipage app and, if the first request is a deep link, runs the page without this script.
def main() -> None:
    """Configure the page, register the shared chart template and route to a page."""
    st.set_page_config(page_title="PokerLab", page_icon=":material/casino:", layout="wide")
    register_template()
    cards.deck_toggle()
    page = st.navigation(
        [
            st.Page(f"views/{name}", title=title, icon=f":material/{icon}:")
            for name, title, icon in PAGES
        ]
    )
    page.run()


# The guard matters: spawned job workers import the entry script under another name.
if __name__ == "__main__":
    main()
