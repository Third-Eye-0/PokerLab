"""Evaluator speed benchmark: ``python -m pokerlab.experiments.benchmark OUTPUT.json``.

Two different rates are measured, in hands per second:

* *exhaustive*: the pass over all C(52,7) = 133,784,560 hands, which builds each hand
  incrementally from shared prefixes;
* *batch*: :func:`~pokerlab.core.evaluator.evaluate_batch` on independent random hands,
  the cost of evaluating an arbitrary hand.

Pure-Python rates are measured with ``NUMBA_DISABLE_JIT=1`` on a sample of random hands.
The pure-Python time for the exhaustive pass is an extrapolation from that batch rate.
Compile time is the first call in a process with an empty Numba cache.
"""

import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.evaluator import category_counts, evaluate_batch
from pokerlab.core.jit import set_thread_count, thread_count

TOTAL_SEVEN: Final = math.comb(52, 7)
SEED: Final = 20261205
BATCH_SIZE: Final = 2_000_000
PYTHON_SAMPLE: Final = 100_000


def random_hands(count: int, seed: int) -> npt.NDArray[np.int64]:
    """``count`` independent uniformly random seven-card hands."""
    rng = np.random.default_rng(seed)
    decks = np.tile(np.arange(52, dtype=np.int64), (count, 1))
    return rng.permuted(decks, axis=1)[:, :7].copy()


def best_time(action: Callable[[], object], repeats: int) -> float:
    """Fastest wall-clock time in seconds over ``repeats`` runs."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return min(times)


def _child(mode: str, cache: str) -> float:
    env = {**os.environ, "NUMBA_CACHE_DIR": cache}
    if mode == "python":
        env["NUMBA_DISABLE_JIT"] = "1"
    done = subprocess.run(
        [sys.executable, "-m", "pokerlab.experiments.benchmark", "--child", mode],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(done.stdout)


def _run_child(mode: str) -> float:
    if mode == "python":
        hands = random_hands(PYTHON_SAMPLE, SEED)
        return PYTHON_SAMPLE / best_time(lambda: evaluate_batch(hands), 1)
    start = time.perf_counter()
    evaluate_batch(random_hands(1, SEED))
    category_counts(5)
    return time.perf_counter() - start


def run() -> dict[str, float | int | str]:
    """Run every measurement and return the results."""
    with tempfile.TemporaryDirectory() as cache:
        compile_seconds = _child("compile", cache)
        python_rate = _child("python", cache)
    hands = random_hands(BATCH_SIZE, SEED)
    evaluate_batch(hands[:1])
    category_counts(7)
    threads = thread_count()
    results: dict[str, float | int | str] = {
        "machine": platform.machine(),
        "python": platform.python_version(),
        "threads": threads,
        "seed": SEED,
        "compile_seconds_empty_cache": compile_seconds,
        "pure_python_batch_hands_per_second": python_rate,
        "pure_python_exhaustive_seconds_extrapolated": TOTAL_SEVEN / python_rate,
    }
    for label, count in (("1_thread", 1), ("all_threads", threads)):
        set_thread_count(count)
        seconds = best_time(lambda: category_counts(7), 5)
        results[f"exhaustive_seconds_{label}"] = seconds
        results[f"exhaustive_hands_per_second_{label}"] = TOTAL_SEVEN / seconds
        results[f"batch_hands_per_second_{label}"] = BATCH_SIZE / best_time(
            lambda: evaluate_batch(hands), 5
        )
    set_thread_count(threads)
    return results


def main(arguments: list[str]) -> None:
    """Command-line entry point."""
    if arguments[:1] == ["--child"]:
        print(_run_child(arguments[1]))
        return
    if len(arguments) != 1:
        raise SystemExit("usage: python -m pokerlab.experiments.benchmark OUTPUT.json")
    results = run()
    output = Path(arguments[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
