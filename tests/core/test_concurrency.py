"""Parallel kernels must be safe to call from several Python threads.

Runs in a subprocess because a failure aborts the interpreter.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = """
import threading
from pokerlab.core.evaluator import category_counts
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.enumeration import enumerate_equity

def work():
    spot = enumerate_equity([parse_range("AsKs"), parse_range("QQ")], parse_cards("QsJs2d"))
    return category_counts(6).tolist(), spot.equity.tolist()

expected = work()
results = []
threads = [
    threading.Thread(target=lambda: results.extend(work() for _ in range(5))) for _ in range(3)
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert len(results) == 15
assert all(result == expected for result in results)
"""


def test_parallel_kernels_survive_concurrent_threads() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT], cwd=ROOT, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr
