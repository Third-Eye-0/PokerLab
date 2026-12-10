"""Card statistics of three starting-hand classes.

For classes i, j, k: the number n_ijk of ordered triples of combos sharing no card (exact),
and the probabilities of the 13 possible showdown orders of the three hands (estimated by
sampling deals for every unordered triple). Computed once and cached on disk.
"""

import functools
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS
from pokerlab.core.evaluator import add_card, strength_of_state
from pokerlab.core.jit import compiled, compiled_nogil, compiled_parallel, prange
from pokerlab.opponent.ranges import CELL

FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]
CLASSES: Final = 169
DEALS: Final = 1000
SEED: Final = 20261205
CACHE: Final = Path(__file__).resolve().parents[2] / "data" / "cache" / "three_way_orders_v1.npz"
_BLOCKS: Final = 256


def _weak_orders() -> tuple[tuple[int, int, int], ...]:
    """Dense ranks (higher is better) of the 13 weak orders of three hands."""
    out = []
    for levels in itertools.product(range(3), repeat=3):
        if set(levels) == set(range(len(set(levels)))):
            out.append((levels[0], levels[1], levels[2]))
    return tuple(out)


ORDERS: Final = _weak_orders()


def _code(a: int, b: int, c: int) -> int:
    def sign(x: int, y: int) -> int:
        return (x > y) - (x < y)

    return (sign(a, b) + 1) * 9 + (sign(b, c) + 1) * 3 + sign(a, c) + 1


def _lookup() -> IntArray:
    table = np.full(27, -1, dtype=np.int64)
    for index, order in enumerate(ORDERS):
        table[_code(*order)] = index
    return table


_LOOKUP: Final = _lookup()


@compiled
def order_of(a: int, b: int, c: int, lookup: IntArray) -> int:
    """Index into :data:`ORDERS` of three hand strengths."""
    ab = 2 if a > b else (0 if a < b else 1)
    bc = 2 if b > c else (0 if b < c else 1)
    ac = 2 if a > c else (0 if a < c else 1)
    return int(lookup[ab * 9 + bc * 3 + ac])


@compiled
def _deal_triple(
    classes: IntArray,
    members: IntArray,
    sizes: IntArray,
    combos: IntArray,
    lookup: IntArray,
    deals: int,
    out: IntArray,
    rng: np.random.Generator,
) -> None:
    """Count showdown orders over ``deals`` uniform disjoint combo triples and boards."""
    hands = np.empty(3, dtype=np.int64)
    strength = np.empty(3, dtype=np.int64)
    done = 0
    while done < deals:
        used = 0
        clash = False
        for p in range(3):
            cls = classes[p]
            h = members[cls, int(rng.random() * sizes[cls])]
            mask = (1 << combos[h, 0]) | (1 << combos[h, 1])
            if used & mask:
                clash = True
                break
            used |= mask
            hands[p] = h
        if clash:
            continue
        state = (0, 0, 0, 0, 0, 0, 0, 0)
        drawn = 0
        while drawn < 5:
            card = int(rng.random() * 52)
            if used & (1 << card):
                continue
            used |= 1 << card
            state = add_card(state, card)
            drawn += 1
        for p in range(3):
            h = hands[p]
            strength[p] = strength_of_state(add_card(add_card(state, combos[h, 0]), combos[h, 1]))
        out[order_of(strength[0], strength[1], strength[2], lookup)] += 1
        done += 1


@compiled_nogil
def _sample_block(
    start: int,
    stride: int,
    triples: IntArray,
    possible: IntArray,
    members: IntArray,
    sizes: IntArray,
    combos: IntArray,
    lookup: IntArray,
    deals: int,
    out: IntArray,
    rng: np.random.Generator,
) -> None:
    for t in range(start, triples.shape[0], stride):
        if possible[t]:
            _deal_triple(triples[t], members, sizes, combos, lookup, deals, out[t], rng)


@compiled_parallel
def _count(
    pairs: IntArray,
    combos: IntArray,
    cell: IntArray,
    per_card: IntArray,
    sizes: IntArray,
    pair_class: IntArray,
    out: IntArray,
) -> None:
    chunks = out.shape[0]
    for chunk in prange(chunks):
        cards = np.empty(4, dtype=np.int64)
        for r in range(chunk, pairs.shape[0], chunks):
            first = pairs[r, 0]
            second = pairs[r, 1]
            cards[0] = combos[first, 0]
            cards[1] = combos[first, 1]
            cards[2] = combos[second, 0]
            cards[3] = combos[second, 1]
            free = out[chunk, cell[first], cell[second]]
            for c in range(sizes.shape[0]):
                free[c] += sizes[c]
            for a in range(4):
                for c in range(sizes.shape[0]):
                    free[c] -= per_card[cards[a], c]
                for b in range(a + 1, 4):
                    free[pair_class[cards[a], cards[b]]] += 1


def triple_counts() -> IntArray:
    """n_ijk, exact: third combos by inclusion-exclusion over the four cards already out."""
    masks = (np.int64(1) << COMBOS).sum(axis=1)
    pairs = np.argwhere((masks[:, None] & masks[None, :]) == 0).astype(np.int64)
    sizes = np.bincount(CELL, minlength=CLASSES).astype(np.int64)
    per_card = np.zeros((52, CLASSES), dtype=np.int64)
    pair_class = np.zeros((52, 52), dtype=np.int64)
    for h in range(NUM_COMBOS):
        a, b = COMBOS[h]
        per_card[a, CELL[h]] += 1
        per_card[b, CELL[h]] += 1
        pair_class[a, b] = pair_class[b, a] = CELL[h]
    out = np.zeros((16, CLASSES, CLASSES, CLASSES), dtype=np.int64)
    _count(pairs, COMBOS, CELL, per_card, sizes, pair_class, out)
    result: IntArray = out.sum(axis=0)
    return result


def unordered_triples() -> IntArray:
    """Every unordered triple of starting-hand classes, with repetition."""
    return np.array(
        list(itertools.combinations_with_replacement(range(CLASSES), 3)), dtype=np.int64
    )


def sample_orders(
    triples: IntArray, possible: npt.NDArray[np.bool_], deals: int, seed: int
) -> IntArray:
    """counts[t, order] for each class triple. The triples are split into blocks with their
    own generators spawned from ``seed``, so the result does not depend on the number of
    threads."""
    sizes = np.bincount(CELL, minlength=CLASSES).astype(np.int64)
    members = np.zeros((CLASSES, 12), dtype=np.int64)
    for c in range(CLASSES):
        members[c, : sizes[c]] = np.flatnonzero(c == CELL)
    children = np.random.SeedSequence(seed, spawn_key=(72,)).spawn(_BLOCKS)
    out: IntArray = np.zeros((triples.shape[0], len(ORDERS)), dtype=np.int64)
    flags: IntArray = possible.astype(np.int64)

    def block(index: int) -> None:
        _sample_block(
            index,
            _BLOCKS,
            triples,
            flags,
            members,
            sizes,
            COMBOS,
            _LOOKUP,
            deals,
            out,
            np.random.default_rng(children[index]),
        )

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(block, range(_BLOCKS)))
    return out


def _expand(triples: IntArray, shares: FloatArray) -> Float32Array:
    """Order probabilities for every ordered triple, shape (13, 169, 169, 169)."""
    out = np.zeros((len(ORDERS), CLASSES, CLASSES, CLASSES), dtype=np.float32)
    for permutation in itertools.permutations(range(3)):
        # Position p of the new triple holds the hand at position permutation[p].
        a, b, c = (triples[:, q] for q in permutation)
        for index, order in enumerate(ORDERS):
            moved = ORDERS.index(
                (order[permutation[0]], order[permutation[1]], order[permutation[2]])
            )
            out[moved, a, b, c] = shares[:, index]
    return out


@functools.cache
def three_way_tables(
    deals: int = DEALS, seed: int = SEED, cache: Path = CACHE
) -> tuple[IntArray, Float32Array]:
    """(n_ijk, order probabilities of shape (13, 169, 169, 169))."""
    triples = unordered_triples()
    counts = triple_counts()
    possible: npt.NDArray[np.bool_] = counts[triples[:, 0], triples[:, 1], triples[:, 2]] > 0
    stored = np.load(cache) if cache.exists() else None
    if stored is not None and int(stored["deals"]) == deals and int(stored["seed"]) == seed:
        orders = stored["orders"].astype(np.int64)
    else:
        orders = sample_orders(triples, possible, deals, seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f"{cache.stem}.partial.npz")
        np.savez(temporary, orders=orders.astype(np.uint32), deals=deals, seed=seed)
        temporary.replace(cache)
    shares = orders / np.maximum(orders.sum(axis=1, keepdims=True), 1)
    # A triple of equal classes is sampled with the seats in random order already, but its
    # estimate need not be exactly symmetric: average over the permutations that fix it.
    symmetric = np.zeros_like(shares)
    weight = np.zeros(triples.shape[0])
    for permutation in itertools.permutations(range(3)):
        fixed = np.all(triples[:, list(permutation)] == triples, axis=1)
        columns = [
            ORDERS.index((o[permutation[0]], o[permutation[1]], o[permutation[2]])) for o in ORDERS
        ]
        symmetric[np.ix_(fixed, columns)] += shares[fixed]
        weight[fixed] += 1
    table = _expand(triples, symmetric / weight[:, None])
    table.setflags(write=False)
    counts.setflags(write=False)
    return counts, table
