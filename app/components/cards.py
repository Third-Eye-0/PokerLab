"""SVG playing cards, the four-colour deck and card entry by button grid."""

from collections.abc import Sequence
from urllib.parse import quote

import streamlit as st

from pokerlab.services import cards_service

FOUR_COLOUR_KEY = "four_colour"
_TWO = {"s": "#111111", "c": "#111111", "h": "#C4122F", "d": "#C4122F"}
_FOUR = {"s": "#111111", "h": "#C4122F", "d": "#0055B8", "c": "#0A7A33"}


def deck_toggle() -> None:
    """Sidebar switch for the four-colour deck."""
    st.sidebar.toggle(
        "Four-colour deck",
        key=FOUR_COLOUR_KEY,
        help="Spades black, hearts red, diamonds blue, clubs green.",
    )


def svg(card: str, four_colour: bool = False, width: int = 46) -> str:
    """One card as an SVG element; ``card`` such as ``"As"``, or ``""`` for a face-down card."""
    height = width * 7 // 5
    frame = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'viewBox="0 0 50 70">'
    )
    if not card:
        return (
            frame + '<rect x="1" y="1" width="48" height="68" rx="6" fill="#3B5B7A" '
            'stroke="#888888"/></svg>'
        )
    rank, suit = card[0], card[1]
    colour = (_FOUR if four_colour else _TWO)[suit]
    shown = "10" if rank == "T" else rank
    return (
        frame + '<rect x="1" y="1" width="48" height="68" rx="6" fill="#FFFFFF" '
        'stroke="#888888"/>'
        f'<text x="25" y="31" text-anchor="middle" font-size="26" font-weight="bold" '
        f'font-family="Helvetica, Arial, sans-serif" fill="{colour}">{shown}</text>'
        f'<text x="25" y="60" text-anchor="middle" font-size="26" fill="{colour}">'
        f"{cards_service.SYMBOLS[suit]}</text></svg>"
    )


def row(cards: Sequence[str], caption: str = "") -> None:
    """A line of cards with a caption."""
    four = bool(st.session_state.get(FOUR_COLOUR_KEY, False))
    # st.html removes inline SVG, so each card is an image holding its SVG.
    drawn = " ".join(
        f'<img src="data:image/svg+xml;utf8,{quote(svg(c, four))}" alt="{c or "face-down card"}">'
        for c in cards
    )
    label = f'<div style="font-size:0.85rem">{caption}</div>' if caption else ""
    st.html(f"<div>{label}{drawn}</div>")


def text_row(text: str, caption: str) -> None:
    """Cards typed as text; nothing is drawn while the text is not yet valid."""
    try:
        found = cards_service.split(text)
    except ValueError:
        return
    if found:
        row(found, caption)


def _used(keys: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for key in keys:
        try:
            found |= set(cards_service.split(str(st.session_state.get(key, ""))))
        except ValueError:
            continue
    return found


def _toggle(target: str, card: str, limit: int) -> None:
    try:
        chosen = list(cards_service.split(str(st.session_state.get(target, ""))))
    except ValueError:
        chosen = []
    if card in chosen:
        chosen.remove(card)
    elif len(chosen) < limit:
        chosen.append(card)
    st.session_state[target] = " ".join(chosen)


def picker(label: str, target: str, others: Sequence[str], limit: int) -> None:
    """A 52-card grid that writes into the text input with key ``target``. Cards entered
    under the keys in ``others`` are disabled. Place it outside any form."""
    with st.expander(f"Pick {label} from the deck"):
        taken = _used(others)
        mine = _used([target])
        deck = cards_service.deck()
        for suit in range(4):
            columns = st.columns(13, gap="small")
            for rank, card in enumerate(deck[13 * suit : 13 * suit + 13]):
                columns[rank].button(
                    card[0] + cards_service.SYMBOLS[card[1]],
                    key=f"pick_{target}_{card}",
                    type="primary" if card in mine else "secondary",
                    disabled=card in taken or (card not in mine and len(mine) >= limit),
                    on_click=_toggle,
                    args=(target, card, limit),
                )


HAND = "Your cards"
BOARD = "Board"
_LABEL_COLOURS: dict[bool, dict[str, str]] = {
    False: {"s": "", "c": "", "h": "red", "d": "red"},
    True: {"s": "", "h": "red", "d": "blue", "c": "green"},
}


def _label(card: str, four_colour: bool) -> str:
    """Button text for a card, with the suit coloured as on the drawn cards."""
    text = f"{'10' if card[0] == 'T' else card[0]}{cards_service.SYMBOLS[card[1]]}"
    colour = _LABEL_COLOURS[four_colour][card[1]]
    return f":{colour}[{text}]" if colour else text


def _place(hand_key: str, board_key: str, target_key: str, card: str) -> None:
    """Remove ``card`` from wherever it is, or add it to the current target if there is room;
    move the target to the board once the hand is complete."""
    hand = list(cards_service.split(str(st.session_state.get(hand_key, ""))))
    board = list(cards_service.split(str(st.session_state.get(board_key, ""))))
    if card in hand:
        hand.remove(card)
        st.session_state[target_key] = HAND
    elif card in board:
        board.remove(card)
    elif st.session_state.get(target_key) == BOARD or len(hand) == 2:
        if len(board) < 5:
            board.append(card)
    else:
        hand.append(card)
        if len(hand) == 2:
            st.session_state[target_key] = BOARD
    st.session_state[hand_key] = " ".join(hand)
    st.session_state[board_key] = " ".join(board)


def _clear(keys: Sequence[str], target_key: str) -> None:
    for key in keys:
        st.session_state[key] = ""
    st.session_state[target_key] = HAND


def deck(hand_key: str, board_key: str, target_key: str) -> None:
    """The whole deck as buttons. A click places a card in the hand or on the board (as
    chosen above the deck) or takes it back. Cards read from the session state keys, which
    must hold valid card text."""
    four = bool(st.session_state.get(FOUR_COLOUR_KEY, False))
    st.session_state.setdefault(target_key, HAND)
    try:
        hand = cards_service.split(str(st.session_state.get(hand_key, "")))
        board = cards_service.split(str(st.session_state.get(board_key, "")))
    except ValueError:
        hand, board = (), ()
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    left.segmented_control(
        "Clicking a card adds it to", [HAND, BOARD], key=target_key, required=True
    )
    right.button(
        "Clear cards",
        key=f"{target_key}_clear",
        on_click=_clear,
        args=([hand_key, board_key], target_key),
        width="stretch",
    )
    full = len(hand) == 2 and len(board) == 5
    for suit in range(4):
        columns = st.columns(13, gap="small")
        for rank, card in enumerate(cards_service.deck()[13 * suit : 13 * suit + 13]):
            chosen = card in hand or card in board
            columns[rank].button(
                _label(card, four),
                key=f"{target_key}_{card}",
                type="primary" if chosen else "secondary",
                disabled=full and not chosen,
                on_click=_place,
                args=(hand_key, board_key, target_key, card),
                width="stretch",
            )
    slots_left, slots_right = st.columns([2, 5])
    with slots_left:
        row([*hand, *([""] * (2 - len(hand)))], HAND)
    with slots_right:
        row([*board, *([""] * (5 - len(board)))], BOARD)
