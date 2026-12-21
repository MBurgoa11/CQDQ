"""Robust soliton distribution and symbol selection of the LT code of each data set.

* RobustSoliton.jeong(): the degree distribution of the encoder of the Jeong et
  al. data sets, also used for the IIBCE data set.
* RobustSoliton.gimpel(): the degree distribution of the encoder of the Gimpel
  et al. data sets.
* RobustSoliton.degree(): the degree chosen by a uniform value.
* select_symbols(): the source symbols combined in the strand with a given seed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .rng_gimpel import GimpelRNG
from .rng_iibce import IIBCERNG
from .rng_jeong import JeongRNG

# random number generator with which each data set was encoded (option --rng)
GENERATORS = {"jeong": JeongRNG, "iibce": IIBCERNG, "gimpel": GimpelRNG}


def round_half_away(x: float) -> int:
    """Rounds to the nearest integer, with ties away from zero."""
    floor = math.floor(abs(x))
    r = floor + 1 if abs(x) - floor >= 0.5 else floor
    return int(math.copysign(r, x))


@dataclass(frozen=True)
class RobustSoliton:
    K: int
    s: float                # S = c ln(K / delta) sqrt(K)
    ks_ratio: int           # degree of the peak of tau
    Z: float                # normalization constant
    robust: np.ndarray      # probability of each degree 1..K
    cumulative: np.ndarray  # cumulative distribution
    is_gimpel: bool = False  # distribution of the Gimpel et al. data sets

    @classmethod
    def jeong(cls, K: int, c: float, delta: float) -> "RobustSoliton":
        """The degree distribution of the Jeong et al. and IIBCE data sets."""
        s = c * math.sqrt(K) * math.log(K / delta)

        soliton = [0.0] * K
        for i in range(1, K + 1):
            soliton[i - 1] = 1 / K if i == 1 else 1 / i / (i - 1)

        tau = [0.0] * K
        ks_ratio = round_half_away(K / s)
        for i in range(1, K + 1):
            if i == ks_ratio:
                tau[i - 1] = s * math.log(s / delta) / K
            if i < ks_ratio:
                tau[i - 1] = s / K / i

        Z = 0.0
        for i in range(K):
            Z = Z + soliton[i] + tau[i]

        robust = [(soliton[i] + tau[i]) / Z for i in range(K)]

        cumulative = [0.0] * K
        for i in range(K):
            cumulative[i] = robust[0] if i == 0 else cumulative[i - 1] + robust[i]

        return cls(K, s, ks_ratio, Z, np.array(robust), np.array(cumulative))

    @classmethod
    def gimpel(cls, K: int, c: float, delta: float) -> "RobustSoliton":
        """The degree distribution of the Gimpel et al. data sets.

        It differs from jeong() in the peak of tau, which is at floor(K/S) instead of
        round(K/S), so with a fractional part of K/S >= 0.5 the degrees do not match.
        Z is computed with the built-in sum(), as in the encoder (since Python 3.12 this
        sum is compensated; the difference with earlier versions is of the order of the
        last bit). ks_ratio stores the pivot floor(K/S).
        """
        S = c * math.log(float(K) / delta) * math.sqrt(float(K))
        pivot = int(math.floor(K / S))
        tau = [S / K * 1 / d for d in range(1, pivot)] + [S / K * math.log(S / delta)] + \
              [0 for d in range(pivot, K)]
        rho = [1.0 / K] + [1.0 / (d * (d - 1)) for d in range(2, K + 1)]
        Z = sum(rho) + sum(tau)
        mu = [(rho[d] + tau[d]) / Z for d in range(K)]
        return cls(K, S, pivot, Z, np.array(mu), np.cumsum(mu), is_gimpel=True)

    def degree(self, u: float) -> int:
        """Degree chosen by the uniform value u: 1 if u < cumulative[0], otherwise the j
        with cumulative[j-2] <= u < cumulative[j-1]. If u >= cumulative[K-1] (possible by
        rounding), it returns 0 (no symbols) with the distribution of the Jeong et al. and
        IIBCE data sets, and K with that of the Gimpel et al. data sets.
        """
        idx = int(np.searchsorted(self.cumulative, u, side="right"))
        if idx < self.K:
            return idx + 1
        return self.K if self.is_gimpel else 0


def distribution(K: int, c: float, delta: float, rng: str) -> RobustSoliton:
    """The degree distribution of the data sets encoded with the generator `rng` (jeong, iibce
    or gimpel)."""
    if rng not in GENERATORS:
        raise ValueError(f"unknown generator: {rng!r} (options: {', '.join(GENERATORS)})")
    return RobustSoliton.gimpel(K, c, delta) if rng == "gimpel" else RobustSoliton.jeong(K, c, delta)


def select_symbols(seed: int, dist: RobustSoliton, generator=JeongRNG) -> np.ndarray:
    """Symbols (1-based indices, in the generator's order) combined in the strand with the given seed.

    The generator of the data set is initialized with the seed, the degree is chosen with
    g.rand() and the symbols are drawn with g.sample_without_replacement. `dist` must be the
    distribution of the same data set (distribution()). Returns an empty array if the degree
    is 0.
    """
    g = generator(seed)
    d = dist.degree(g.rand())
    if d == 0:
        return np.empty(0, dtype=np.int64)
    return g.sample_without_replacement(dist.K, d)
