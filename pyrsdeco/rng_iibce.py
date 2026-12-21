"""Pseudo-random number generator of the encoder of the IIBCE data set.

    IIBCERNG(seed)                           generator initialized with the seed
    g.rand() / g.rand(m)                     uniform value(s) in (0, 1)
    g.randi(imax) / g.randi(imax, m)         uniform integer(s) in 1..imax
    g.randperm(n) / g.randperm(n, k)         k distinct integers of 1..n
    g.sample_without_replacement(n, k)       symbol selection of a strand

The seed initializes an MT19937 generator with init_by_array([seed])."""
from __future__ import annotations

import math
import random

import numpy as np

MAX_SEED = 2**32 - 1


class IIBCERNG:
    """Generator of the IIBCE data set, initialized with the given seed."""

    def __init__(self, seed: int) -> None:
        if int(seed) != seed or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"the seed must be an integer in [0, {MAX_SEED}]: {seed!r}")
        self._mt = random.Random(int(seed))  # init_by_array([seed])

    def _uniform(self) -> float:
        u = self._mt.random()
        while u == 0.0:
            u = self._mt.random()
        return u

    def rand(self, m: int | None = None):
        """A uniform value in (0, 1), or an array of m values (the same values, in the same order)."""
        if m is None:
            return self._uniform()
        return np.array([self._uniform() for _ in range(m)], dtype=np.float64)

    def randi(self, imax: int, m: int | None = None):
        """A uniform integer in 1..imax, or an array of m of them."""
        if m is None:
            return math.floor(imax * self._uniform()) + 1
        return np.floor(imax * self.rand(m)).astype(np.int64) + 1

    def randperm(self, n: int, k: int | None = None) -> np.ndarray:
        """k distinct integers of 1..n (a permutation of 1..n if k is not given)."""
        n = int(n)
        k = n if k is None else int(k)
        if n < 0 or not 0 <= k <= n:
            raise ValueError(f"0 <= k <= n is required (n={n}, k={k})")
        r = [self._uniform() for _ in range(k)]
        moved: dict[int, int] = {}  # position (0-based) -> value (0-based) if it was altered
        for i in range(k):
            j = i + math.floor(r[i] * (n - i))
            vi, vj = moved.get(i, i), moved.get(j, j)
            moved[i], moved[j] = vj, vi
        return np.array([moved.get(i, i) + 1 for i in range(k)], dtype=np.int64)

    def sample_without_replacement(self, n: int, k: int) -> np.ndarray:
        """The k symbols (1..n) selected for a strand of degree k: randperm(n, k)."""
        return self.randperm(n, k)
