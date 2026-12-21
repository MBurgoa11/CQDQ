"""Reed-Solomon decoder of the original algorithm of Jeong et al., reproduced step by step.

Functions take and return vectors as lists of integers 0..255 (the elements of
GF(2^8)) and use 1-based positions where the original does, for example in
erasures and in the output of findroots.

fcr is the power of the first root of the generator polynomial: 1 (roots
alpha and alpha^2, as in the Jeong et al. and IIBCE data sets) or 0 (roots 1 and
alpha, as in the Gimpel et al. data sets). With fcr = 0 only the syndrome,
evaluated at alpha^0..alpha^(r-1), and the value of each error, multiplied in
Forney's algorithm by X = alpha^(position - 1), change; the rest of the
algorithm is the same."""
from __future__ import annotations

import math

from .gf256 import (DecoderError, add, conv, gfalog_t, inv_t, mul, polydegree, polyeval,
                    polyeval_ordinary, to_gf)


def _differing_bases(a: int, b: int) -> list[bool]:
    """For i = 0..3, whether bits (2i, 2i+1) of a and b differ (least significant bits first)."""
    x = a ^ b
    return [((x >> (2 * i)) & 3) != 0 for i in range(4)]


def _validate_fcr(fcr: int) -> None:
    if fcr not in (0, 1):
        raise ValueError(f"fcr must be 0 or 1 (got {fcr!r})")


def syndrome(cod: list[int], n: int, r: int, fcr: int = 1) -> list[int]:
    _validate_fcr(fcr)
    s = []
    for l in range(r):
        res = 0
        for j in range(1, n + 1):
            # coef * gfalog_t(j) * (gfalog_t(j)^l): the power is computed with ordinary arithmetic
            coef = mul(cod[j - 1], gfalog_t(j)) if fcr == 1 else cod[j - 1]
            coef = mul(coef, to_gf(gfalog_t(j) ** l))
            res ^= coef
        s.append(res)
    return s


def _division(dividend: list[int], divisor: list[int]) -> tuple[list[int], list[int]]:
    max_size = len(divisor)
    q = [0] * max_size
    r = list(dividend)
    deg_dividend = polydegree(r)
    deg_divisor = polydegree(divisor)
    inv_d = 1 if divisor[deg_divisor] == 0 else inv_t(divisor[deg_divisor])
    while deg_dividend >= deg_divisor:
        coef = mul(r[deg_dividend], inv_d)
        if coef == 0:
            raise DecoderError("division: the remainder does not change and the loop would not end")
        pos = deg_dividend - deg_divisor  # 0-based
        if pos >= len(q):
            q.extend([0] * (pos + 1 - len(q)))
        q[pos] = coef
        for i in range(1, max_size + 1):
            index = deg_dividend - deg_divisor + i  # 1-based
            if index <= len(r):
                r[index - 1] ^= mul(coef, divisor[i - 1])
        deg_dividend = polydegree(r)
    return q, r


def _eucalg(r: int, syn: list[int], rho: int) -> tuple[list[int], list[int]]:
    max_size = r + 1
    r_prev = [0] * max_size
    r_prev[max_size - 1] = 1
    r_curr = list(syn) + [0]
    t_prev = [0] * max_size
    t_curr = [0] * max_size
    t_curr[0] = 1
    t = (max_size - 1 + rho) / 2
    while sum(1 for x in r_curr if x != 0) != len(r_curr):
        if polydegree(r_curr) < math.floor(t):
            break
        q, remainder = _division(r_prev, r_curr)
        r_prev, r_curr = r_curr, remainder
        aux = t_curr
        t_curr = add(t_prev, conv(q, t_curr)[:max_size])
        t_prev = aux
    deg_lambda = polydegree(t_curr)
    c = 1 if t_curr[deg_lambda] == 0 else inv_t(t_curr[deg_lambda])
    gamma = [mul(x, c) for x in r_curr]
    lam = [mul(x, c) for x in t_curr]
    return gamma, lam


def _findroots(p: list[int], n: int) -> list[int]:
    return [i for i in range(1, n + 1) if polyeval(p, inv_t(gfalog_t(i))) == 0]


def _lambdaprime(lam: list[int]) -> list[int]:
    der = [0] * (len(lam) - 1)
    i = 2
    while i < len(lam):  # formal derivative in GF(2^8): only the odd powers of lambda remain
        der[i - 2] = lam[i - 1]
        i += 2
    return der


def _forneyalg(gamma: list[int], lam: list[int], n: int, fcr: int = 1) -> list[int]:
    err_val = [0] * n
    derivative = _lambdaprime(lam)
    for loc in _findroots(lam, n):
        alpha_inv = inv_t(gfalog_t(loc))
        gamma_alpha = polyeval(gamma, alpha_inv)
        der_alpha = polyeval_ordinary(derivative, alpha_inv)
        factor = 1 if der_alpha == 0 else inv_t(der_alpha)
        err_val[loc - 1] = mul(gamma_alpha, factor)
        if fcr == 0:  # X^(1 - fcr) Omega(X^-1) / Lambda'(X^-1)
            err_val[loc - 1] = mul(err_val[loc - 1], gfalog_t(loc))
    return err_val


def rs_decoder(dec: list[int], n: int, r: int, era: list[int] | None = None,
               dis: int = 1, fcr: int = 1) -> tuple[int, list[int] | None, int]:
    """RS decoding of the word dec (n bytes, r of them parity) with the erasures era.

    Returns (incb, retval, c): retval is the decoded word (None if it cannot be decoded) 
    and c the outcome (0 no errors, 1 and 3 corrected, 2 uncorrectable).
    era is the concatenation of blocks of 6 values [value, position, q1, q2, q3, q4]
    (1-based position).
    fcr: first root of the generator (1: Jeong et al. and IIBCE data sets, 0: Gimpel et al.).
    """
    era = [] if era is None else list(era)
    if n <= 1 or n > 255:
        raise DecoderError("Invalid parameter n: out of range.")
    if len(dec) != n:
        raise DecoderError("Invalid parameter dec: incorrect size.")
    if r <= 0 or r >= n:
        raise DecoderError("Invalid parameter r: out of range.")
    if len(era) % 6 != 0:
        raise DecoderError("Invalid parameter era: input was not loaded correctly.")

    incb = 0
    rho = 0
    M = [1]
    to_decode = [to_gf(x) for x in dec]
    syn = syndrome(to_decode, n, r, fcr)
    era_aux: list[int] = []

    if era:
        rho += 1
        M = conv(M, [1, gfalog_t(era[1])])
        era_aux = era[0:6]
        i = 8  # 1-based index
        while i < len(era):
            if era[i - 7] != era[i - 1]:  # position different from that of the previous block
                rho += 1
                M = conv(M, [1, gfalog_t(era[i - 1])])
                era_aux = era_aux + era[i - 2:i + 4]  # the whole block
            i += 6

    if rho > 0:
        syn = conv(M, syn)[:r]

    if all(s == 0 for s in syn):
        return incb, to_decode, 0

    gamma, lam = _eucalg(r, syn, rho)
    roots = _findroots(lam, n)
    if (len(roots) != polydegree(lam) or rho > r
            or (len(roots) == 0 and rho == 0)):
        return incb, None, 2

    lambdamod = conv(lam, M)
    err_val = _forneyalg(gamma, lambdamod, n, fcr)
    j = [i + 1 for i, v in enumerate(err_val) if v != 0]
    retval = add(to_decode, err_val)

    if dis == 0:
        if era:
            if not j:
                raise DecoderError("index j(1) out of range: j is empty")
            if era_aux[0] == retval[j[0] - 1]:
                return 1, retval, 0
        return incb, retval, 1

    era_pos = era_aux[1::6]
    era_val = era_aux[0::6]
    all_equal = True
    for e, (pos, val) in enumerate(zip(era_pos, era_val)):
        differ = _differing_bases(to_gf(val), retval[pos - 1])
        for i in range(4):
            if differ[i] and era_aux[6 * e + 2 + i] == 0:
                return 1, retval, 3
        if any(differ):
            all_equal = False

    others = sorted(set(j) - set(era_pos))
    for pos in others:
        if sum(_differing_bases(to_decode[pos - 1], retval[pos - 1])) > 1:
            return 1, retval, 3

    if all_equal and not others:
        return 1, retval, 0
    return incb, retval, 1


def marked_symbols(q: list[int], n: int) -> list[int]:
    """Positions (1-based) of the bytes with some quality mark."""
    marked = [0] * n
    for idx, v in enumerate(q, start=1):
        if v != 0:
            pos = math.ceil(idx / 4)
            if pos > len(marked):  # the original grows Q when assigning out of range
                marked.extend([0] * (pos - len(marked)))
            marked[pos - 1] = 1
    return [p for p, v in enumerate(marked, start=1) if v]


def single_symbol_rule(codeword: list[int], decoded: list[int] | None, cnumerr: int,
                       q: list[int], pos: int) -> int:
    """Queue of a strand with a single marked symbol (at position pos, 1-based) decoded by error
    correction. If the RS decoder corrected only that symbol, cnumerr = 1 (queue U1) if a single
    base changed, or if every base that changed is marked; 3 (queue U2) if several bases changed
    and some of them is not marked. Thus the rule can only move strands from U2 to U1. Other
    values of cnumerr (0, uncorrectable 2, or a correction elsewhere) are returned unchanged."""
    if cnumerr not in (1, 3):
        return cnumerr
    changed = [i + 1 for i, (a, b) in enumerate(zip(codeword, decoded)) if to_gf(a) != b]
    if changed != [pos]:
        return cnumerr
    differ = _differing_bases(to_gf(codeword[pos - 1]), decoded[pos - 1])
    if sum(differ) == 1:
        return 1
    marks = q[4 * pos - 4:4 * pos]
    unmarked = any(d and marks[i] == 0 for i, d in enumerate(differ))
    return 3 if unmarked else 1


def rsdecoding(codeword: list[int], n: int, k: int, q: list[int],
               single_symbol: bool = False, single_queue: bool = False,
               fcr: int = 1) -> tuple[int, list[int] | None, int]:
    """q are the per-base quality marks (length 4n). If exactly 2 bytes have some 
    mark, they are decoded as erasures.

    single_symbol=True: if exactly 1 byte has marks, the strand is decoded by
    error correction, but its queue comes from single_symbol_rule.
    The decoded strand does not change.

    single_queue=True: every corrected strand gets cnumerr = 1 (queue U1),
    no matter how many bases changed; three outcomes remain: 0 no errors, 
    1 corrected and 2 uncorrectable (discarded).

    cnumerr: 0 no errors, 1 corrected (queue U1), 3 corrected (queue U2),
    2 uncorrectable.
    """
    used = 0
    qpos = marked_symbols(q, n)

    if len(qpos) == 2:
        era = []
        for p in qpos:
            era += [codeword[p - 1], p] + list(q[4 * p - 4:4 * p])
        codeword_aux = list(codeword)
        codeword_aux[era[1] - 1] = 0
        codeword_aux[era[7] - 1] = 0
        _, decoded, cnumerr = rs_decoder(codeword_aux, n, n - k, era, 1, fcr)
    else:
        _, decoded, cnumerr = rs_decoder(codeword, n, n - k, fcr=fcr)
        if single_symbol and len(qpos) == 1:
            cnumerr = single_symbol_rule(codeword, decoded, cnumerr, q, qpos[0])
    if single_queue and cnumerr == 3:
        cnumerr = 1
    return used, decoded, cnumerr
