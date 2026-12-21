"""Arithmetic in GF(2^8).

The field is built with the primitive polynomial D^8 + D^4 + D^3 + D^2 + 1 (285),
and primitive element alpha = 2.
"""
from __future__ import annotations

PRIMITIVE_POLYNOMIAL = 0x11D  # 285


class DecoderError(RuntimeError):
    """A situation in which the decoder would fail (or never terminate)."""


def _build_tables():
    gfalog = []
    x = 1
    for _ in range(256):
        gfalog.append(x)
        x <<= 1
        if x & 0x100:
            x ^= PRIMITIVE_POLYNOMIAL
    log = [None] * 256
    for i in range(255):
        log[gfalog[i]] = i
    inv = [gfalog[(255 - log[v]) % 255] for v in range(1, 256)] + [0]
    return tuple(gfalog), tuple(log), tuple(inv)


GFALOG, LOG, INV = _build_tables()


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GFALOG[(LOG[a] + LOG[b]) % 255]


def to_gf(x) -> int:
    """Conversion of a number to an element of GF(2^8): it must be an integer in 0..255."""
    if x != int(x) or not 0 <= x <= 255:
        raise DecoderError(f"value outside GF(2^8): {x!r}")
    return int(x)


def one_based(table, i):
    """table(i) with 1-based indexing (error if i is not a valid index)."""
    if i != int(i) or not 1 <= i <= len(table):
        raise DecoderError(f"index {i!r} out of range (1..{len(table)})")
    return table[int(i) - 1]


def inv_t(i):
    """inv_t(i) of the original decoder: inverse of i for i in 1..255; inv_t(256) = 0."""
    return one_based(INV, i)


def gfalog_t(i):
    """gfalog_t(i): alpha^(i-1) for i in 1..256."""
    return one_based(GFALOG, i)


def add(a: list[int], b: list[int]) -> list[int]:
    """Element-wise sum of two vectors of the same length."""
    if len(a) != len(b):
        raise DecoderError("vectors of different length")
    return [x ^ y for x, y in zip(a, b)]


def conv(a: list[int], b: list[int]) -> list[int]:
    """Polynomial product over GF(2^8) (convolution of the coefficient vectors)."""
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j, y in enumerate(b):
            out[i + j] ^= mul(x, y)
    return out


def polyeval(p: list[int], x: int) -> int:
    """Evaluation in GF(2^8): sum of p(i) * x^(i-1)."""
    res = 0
    power = 1
    for coef in p:
        res ^= mul(coef, power)
        power = mul(power, x)
    return res


def polyeval_ordinary(p: list[int], x: int) -> int:
    res = 0
    for i, coef in enumerate(p):
        res += coef * x**i
    return res


def polydegree(p: list[int]) -> int:
    """Index (0-based) of the last nonzero coefficient; 0 if all are zero."""
    for i in range(len(p) - 1, -1, -1):
        if p[i] != 0:
            return i
    return 0
