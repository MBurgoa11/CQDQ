"""Pseudo-random number generator of the encoder of the Gimpel et al. data sets.

    GimpelRNG(seed)                          generator initialized with the seed
    g.rand()                                 uniform value in [0, 1), which chooses the degree
    g.sample_without_replacement(K, d)       the d symbols (1..K) of a strand of degree d

The generator is an MT19937 initialized with init_by_array([seed]), and the
symbols are drawn with getrandbits. The degree distribution of these data sets
is soliton.RobustSoliton.gimpel, and the source data are padded with zeros
(codes.source_data).
"""
from __future__ import annotations

import random

import numpy as np

MAX_SEED = 2**32 - 1


class GimpelRNG:
    """Generator of the Gimpel et al. data sets, initialized with the given seed."""

    def __init__(self, seed: int) -> None:
        if int(seed) != seed or not 0 <= seed <= MAX_SEED:
            raise ValueError(f"the seed must be an integer in [0, {MAX_SEED}]: {seed!r}")
        self._r = random.Random(int(seed))

    def rand(self) -> float:
        """A uniform value in [0, 1), with which the degree of the strand is chosen."""
        return self._r.random()

    def sample_without_replacement(self, n: int, k: int) -> np.ndarray:
        """k distinct symbols of 1..n, in the order in which they are drawn."""
        return np.array(self._r.sample(range(int(n)), int(k)), dtype=np.int64) + 1
