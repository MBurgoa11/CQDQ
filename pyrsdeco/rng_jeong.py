"""Pseudo-random number generator of the encoder of the Jeong et al. data sets.

    JeongRNG(seed)                           generator initialized with the seed
    g.rand() / g.rand(m)                     uniform value(s) in [0, 1)
    g.randi(imax) / g.randi(imax, m)         uniform integer(s) in 1..imax
    g.randperm(n) / g.randperm(n, k)         k distinct integers of 1..n
    g.sample_without_replacement(n, k)       symbol selection of a strand

The seed initializes an MT19937 generator with init_genrand(seed)."""
from __future__ import annotations

import numpy as np

MAX_SEED = 2**32 - 1
MT_ZERO_SEED = 5489


class JeongRNG:
    """Generator of the Jeong et al. data sets, initialized with the given seed."""

    def __init__(self, seed: int) -> None:
        if int(seed) != seed or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"the seed must be an integer in [0, {MAX_SEED}]: {seed!r}")
        seed = int(seed)
        self._rs = np.random.RandomState(MT_ZERO_SEED if seed == 0 else seed)

    def rand(self, m: int | None = None):
        """A uniform value in [0, 1), or an array of m values (the same values, in the same order)."""
        return self._rs.random_sample(m)

    def randi(self, imax: int, m: int | None = None):
        """A uniform integer in 1..imax, or an array of m of them."""
        if m is None:
            return int(self.rand() * imax) + 1
        return np.floor(self.rand(m) * imax).astype(np.int64) + 1

    def randperm(self, n: int, k: int | None = None) -> np.ndarray:
        """k distinct integers of 1..n (a permutation of 1..n if k is not given)."""
        n = int(n)
        k = n if k is None else int(k)
        if n < 0 or not 0 <= k <= n:
            raise ValueError(f"0 <= k <= n is required (n={n}, k={k})")
        if 4 * k < n:
            return self._randperm_sparse(n, k)
        if k == n:
            return self._randperm_full(n)
        return self._randperm_sequential(n, k)

    def sample_without_replacement(self, n: int, k: int) -> np.ndarray:
        """The k symbols (1..n) selected for a strand of degree k: randperm(n, k)."""
        return self.randperm(n, k)

    def _randperm_sparse(self, n: int, k: int) -> np.ndarray:
        u = self.rand(k)
        moved: dict[int, int] = {}  # position (0-based) -> value (0-based) if it was altered
        out = np.empty(k, dtype=np.int64)
        for i in range(k):
            m = n - i
            j = int(u[i] * m)
            out[i] = moved.get(j, j) + 1
            moved[j] = moved.get(m - 1, m - 1)
        return out

    def _randperm_sequential(self, n: int, k: int) -> np.ndarray:
        u = self.rand(2 * k)
        out = [0] * k
        previous = 0    # last value chosen (values come out in increasing order)
        remaining = n   # values still available: previous+1 .. n
        for i in range(k):
            missing = k - i
            v = u[2 * i]
            # Skip S = number of values left out before the next chosen one.
            # S = min{s : v < P(S <= s)}, with P(S > s) computed as a product.
            skip = 0
            survive = (remaining - missing) / remaining  # P(S > 0)
            while v >= 1 - survive:
                skip += 1
                survive = survive * (remaining - missing - skip) / (remaining - skip)
            x = previous + 1 + skip
            previous = x
            remaining -= skip + 1
            # "Inside-out" insertion at a random position between 0 and i.
            pos = int(u[2 * i + 1] * (i + 1))
            out[i] = out[pos]
            out[pos] = x
        return np.array(out, dtype=np.int64)

    def _randperm_full(self, n: int) -> np.ndarray:
        a = list(range(1, n + 1))
        if n > 1:
            u = self.rand(n - 1)
            for i in range(1, n):
                j = int(u[i - 1] * (i + 1))
                a[i], a[j] = a[j], a[i]
        return np.array(a, dtype=np.int64)
