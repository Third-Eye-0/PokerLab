"""Typed access to Numba, with kernels that also run as pure Python.

Kernels are written as ordinary Python and compiled with ``numba.njit(cache=True)``.
Setting the environment variable ``NUMBA_DISABLE_JIT=1`` makes Numba leave them
uncompiled; this is the pure-Python fallback used by the equivalence test and benchmark.

Numba's on-disk cache is invalidated by edits to the file defining a kernel, not by edits
to modules it reads constants from; delete ``__pycache__`` after changing such constants.
"""

import functools
import threading
from collections.abc import Callable
from typing import Any, TypeVar, cast

import numba

F = TypeVar("F", bound=Callable[..., Any])

_PARALLEL_LOCK = threading.RLock()
"""Numba's default ``workqueue`` threading layer aborts the process if two Python threads
enter parallel kernels at once, so entry is serialised. Each kernel already uses every
configured thread."""


def compiled(function: F) -> F:
    """Compile ``function`` to machine code."""
    return cast(F, numba.njit(cache=True)(function))


def compiled_uncached(function: F) -> F:
    """Like :func:`compiled`, but compiled afresh in every process.

    Required for self-recursive kernels and their callers: reloading them from Numba's
    on-disk cache crashes the interpreter (segmentation fault with Numba 0.68).
    """
    return cast(F, numba.njit(cache=False)(function))


def compiled_nogil(function: F) -> F:
    """Like :func:`compiled`, releasing the interpreter lock, so that independent calls
    (each with its own generator) can run on Python threads."""
    return cast(F, numba.njit(cache=True, nogil=True)(function))


def compiled_parallel(function: F) -> F:
    """Like :func:`compiled`, with ``prange`` loops run across threads.

    The result may be called from any Python thread, but not from other compiled code.
    """
    kernel = numba.njit(cache=True, parallel=True)(function)

    @functools.wraps(function)
    def locked(*args: Any, **kwargs: Any) -> Any:
        with _PARALLEL_LOCK:
            return kernel(*args, **kwargs)

    return cast(F, locked)


prange: Callable[..., range] = numba.prange


def thread_count() -> int:
    """Number of threads parallel kernels currently use."""
    return int(numba.get_num_threads())


def set_thread_count(threads: int) -> None:
    """Set the number of threads used by parallel kernels."""
    numba.set_num_threads(threads)
