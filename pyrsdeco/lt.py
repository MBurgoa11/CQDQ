"""Decoding stage: inner RS decoding of each strand, queues and LT (peeling) decoding.

Two decoding stages are implemented:

* Db (decode_db): the decoding stage of the algorithm
  of Jeong et al. Strands that are RS codewords go to the LT decoder in order; 
  corrected strands are stored in a single queue that is fed to the LT decoder 
  after all strands have been read.

* DQt (decode_dq): the proposed decoding stage. Bases with quality
  <= t within the (at most) two least reliable bytes of the strand are marked;
  a strand with exactly two marked bytes is decoded with erasures. Corrected
  strands go to queue U1 when the correction is consistent (a single base
  changed, or all changed bases are marked) and to U2 otherwise; U1 is fed to
  the LT decoder before U2.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Sequence

from .codes import SEED_BITS, Code
from .gf256 import DecoderError
from .rs import rsdecoding
from .soliton import GENERATORS, distribution, select_symbols

SUCCESS, FAILURE_WRONG_DATA, FAILURE_INCOMPLETE = 1, 2, 0
RESULT_MESSAGES = {SUCCESS: "success: all symbols inferred and equal to the source data",
                   FAILURE_WRONG_DATA: "failure: all symbols inferred but different from the source data",
                   FAILURE_INCOMPLETE: "failure: not all symbols could be inferred"}


# ---------------------------------------------------------------- conversions

def rs_word(bits: Sequence[int]) -> list[int]:
    """The bytes of the strand (most significant bit first), in reverse order."""
    out = []
    for i in range(len(bits) // 8):
        v = 0
        for b in bits[8 * i:8 * i + 8]:
            v = (v << 1) | b
        out.append(v)
    return out[::-1]


def bits_of_word(word: Sequence[int]) -> list[int]:
    """Inverse of rs_word (bytes in reverse order, each one to 8 bits, most significant first)."""
    bits = []
    for v in reversed(word):
        bits.extend((v >> (7 - t)) & 1 for t in range(8))
    return bits


def _integer(bits: Sequence[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def strand_seed(bits: Sequence[int]) -> int:
    """The seed: the first 32 bits, most significant first."""
    return _integer(bits[:SEED_BITS])


def strand_payload(bits: Sequence[int], payload_bits: int) -> int:
    """The payload bits after the seed, as an integer."""
    return _integer(bits[SEED_BITS:SEED_BITS + payload_bits])


# ------------------------------------------------------------------ decoder

@dataclass
class DecodingResult:
    result: int                  # 1 success, 2 all inferred but wrong data, 0 not all inferred
    strands_read: int            # strands read from the file
    lt_real_n: int               # strands stored with two or more symbols not yet inferred
    lt_decoding_observance: int  # strands fed to the LT decoder with some symbol not yet inferred
    real_trial: int
    queue_fed: int               # corrected strands fed from the queues (k)
    queue_size: int              # corrected strands stored in the queues
    queue2: int                  # strands with cnumerr = 3 (queue U2)
    inferred: int                # source symbols inferred
    cnumerr_counts: dict[int, int] = field(default_factory=dict)
    values: list[int] | None = None  # values of the source symbols, if requested

    @property
    def message(self) -> str:
        return RESULT_MESSAGES[self.result]


class LTDecoder:
    """Decoding of one file of consensus strands."""

    def __init__(self, code: Code, data: Sequence[int] | None = None) -> None:
        """data: the K source symbols (codes.source_data), to tell a correct decoding (1) from a wrong
        one (2); without data, inferring all symbols counts as success."""
        if data is not None and len(data) != code.K:
            raise ValueError(f"the source data have {len(data)} symbols and the code has K = {code.K}")
        self.code = code
        self.format = code.format
        self.data = None if data is None else list(data)
        self.dist = distribution(code.K, code.c, code.delta, code.rng)
        self._generator = GENERATORS[code.rng]
        self._cache: dict[int, list[int]] = {}

    def symbols(self, seed: int) -> list[int]:
        """The symbols (1-based) combined in the strand with the given seed, sorted."""
        if seed not in self._cache:
            self._cache[seed] = sorted(set(select_symbols(seed, self.dist, self._generator).tolist()))
        return self._cache[seed]

    def _check(self, strands: Sequence[Sequence[int]]) -> None:
        f = self.format
        for s in strands:
            if len(s) != f.strand_bits:
                raise ValueError(f"a strand has {len(s)} bits ({len(s) // 2} nt) and the format expects "
                                 f"{f.strand_bits} ({f.bases} nt, {f.payload_bytes} payload bytes)")

    def _result(self, lt: "_PeelingDecoder", strands_read: int, real_trial: int, k: int, queue_size: int,
                queue2: int, counts: dict[int, int], return_values: bool) -> DecodingResult:
        if lt.n_inferred != self.dist.K:
            result = FAILURE_INCOMPLETE
        else:
            result = SUCCESS if self.data is None or lt.value == self.data else FAILURE_WRONG_DATA
        return DecodingResult(result, strands_read, lt.lt_real_n, lt.observance, real_trial, k, queue_size,
                              queue2, lt.n_inferred, counts, list(lt.value) if return_values else None)

    def decode_dq(self, strands: Sequence[Sequence[int]], marks: Sequence[int],
                  return_values: bool = False) -> DecodingResult:
        """DQ: marks are the erasure marks of every base of every strand, concatenated
        (consensus.erasure_marks with threshold t)."""
        self._check(strands)
        K = self.dist.K
        N = len(strands)
        f = self.format
        nt = f.bases
        lt = _PeelingDecoder(self)

        corrected: list[list[int]] = []
        queue2: list[list[int]] = []
        q2 = 0
        trial_number = 0
        real_trial = 0
        k = 0
        corrected_size = 0
        counts: dict[int, int] = {}

        while real_trial < N and lt.n_inferred != K:
            if trial_number < N:
                trial_number += 1
                bits = strands[trial_number - 1]
                q = marks[nt * (trial_number - 1):nt * trial_number]
                if len(q) != nt:
                    raise DecoderError("fewer erasure marks than strands")
                _, decoded, cnumerr = rsdecoding(rs_word(bits), f.strand_bytes, f.data_bytes, list(reversed(q)),
                                                 True, False, f.fcr)
                counts[cnumerr] = counts.get(cnumerr, 0) + 1
                if cnumerr == 0:
                    real_trial += 1
                    lt.feed(bits)
                elif cnumerr == 2:
                    real_trial += 1
                elif cnumerr == 1:
                    corrected.append(bits_of_word(decoded))
                else:
                    queue2.append(bits_of_word(decoded))
                    q2 += 1
            else:
                corrected = corrected + queue2
                corrected_size = len(corrected)
                while k < corrected_size and lt.n_inferred != K:
                    k += 1
                    real_trial += 1
                    lt.feed(corrected[k - 1])
                break

        return self._result(lt, trial_number, real_trial, k, corrected_size, q2, counts, return_values)

    def _rs_single_queue(self, bits: Sequence[int]) -> tuple[list[int], int, list[int] | None]:
        """(received word, cnumerr, decoded word) in strand order, for decode_db: without marks and 
        with a single queue; cnumerr 0, 1 (corrected, whether one or several bases changed) or -1 
        (uncorrectable, no word)."""
        f = self.format
        word = rs_word(bits)
        _, decoded, cnumerr = rsdecoding(word, f.strand_bytes, f.data_bytes, [0] * f.bases, False, True, f.fcr)
        return word[::-1], (-1 if cnumerr == 2 else cnumerr), (None if decoded is None else decoded[::-1])

    def decode_db(self, strands: Sequence[Sequence[int]], pairs: Sequence[int],
                  return_values: bool = False) -> DecodingResult:
        """Db: 
        pairs: 1 and 2 on the two strands of a
        cluster of 2 reads without consensus (written one after the other), 0 on the rest
        (consensus.tie_pairs). Each strand is decoded without marks.
        - cnumerr = 0: the strand goes to the LT decoder. If it is the first of a pair
          (pairs = 1), the second one is skipped.
        - if it is the first of a pair and is not a codeword, the second one is decoded: if it is
          a codeword it goes to the LT decoder; otherwise both corrected strands go to the queue
          and the pair counts as a single read in real_trial. An
          uncorrectable strand has no word and adds nothing.
        - cnumerr = 1 with exactly one byte changed: the corrected strand goes to the queue
          (without counting in real_trial); any other case is discarded.
        After the last strand, the queue is fed to the LT decoder, in order."""
        self._check(strands)
        K = self.dist.K
        N = len(strands)
        lt = _PeelingDecoder(self)
        to_bits = lambda word: bits_of_word(list(reversed(word)))  # noqa: E731

        def pair_of(t: int) -> int:
            if t > len(pairs):
                raise DecoderError(f"there are {len(pairs)} pair marks and {N} strands")
            return pairs[t - 1]

        def strand(t: int) -> Sequence[int]:
            if t > N:
                raise DecoderError(f"index {t} out of range: the first strand of a pair is the last strand")
            return strands[t - 1]

        corrected: list[list[int]] = []
        trial_number = 0
        real_trial = 0
        k = 0
        corrected_size = 0
        counts: dict[int, int] = {}

        while real_trial < N and lt.n_inferred != K:
            skip = False
            if trial_number < N:
                trial_number += 1
                word, cnumerr, decoded = self._rs_single_queue(strand(trial_number))
                if pair_of(trial_number) == 1:
                    if cnumerr == 0:
                        skip = True
                    else:
                        first = decoded
                        trial_number += 1
                        word, cnumerr, decoded = self._rs_single_queue(strand(trial_number))
                        if cnumerr != 0:
                            for d in (first, decoded):
                                if d is not None:
                                    corrected.append(to_bits(d))
                            cnumerr = 5
                            real_trial -= 1
                counts[cnumerr] = counts.get(cnumerr, 0) + 1
                if cnumerr == 0:
                    real_trial += 1
                    lt.feed(strands[trial_number - 1])
                elif cnumerr == 1 and sum(a != b for a, b in zip(word, decoded)) == 1:
                    corrected.append(to_bits(decoded))
                else:
                    real_trial += 1
                if skip:
                    trial_number += 1
            else:
                corrected_size = len(corrected)
                while k < corrected_size and lt.n_inferred != K:
                    k += 1
                    real_trial += 1
                    lt.feed(corrected[k - 1])
                break

        return self._result(lt, trial_number, real_trial, k, corrected_size, 0, counts, return_values)


class _PeelingDecoder:
    """LT (peeling) inference of one file: inferred symbols, stored strands and propagation."""

    def __init__(self, decoder: LTDecoder) -> None:
        K = decoder.dist.K
        self.symbols = decoder.symbols
        self.payload_bits = decoder.format.payload_bits
        self.inferred = [False] * K
        self.value = [0] * K          # value of each source symbol, once inferred
        self.n_inferred = 0
        self.state: list[set[int]] = []     # symbols not yet inferred of each stored strand (1-based)
        self.row_payload: list[int] = []    # its payload, minus the symbols already inferred
        self.number: list[int] = []         # its number of symbols not yet inferred
        self.rows_of: dict[int, list[int]] = {}
        self.degree_one: list[int] = []     # rows with number == 1 (heap, lazy deletion)
        self.lt_real_n = 0
        self.observance = 0

    def _infer(self, symbol: int, sub: int) -> None:
        self.value[symbol - 1] = sub
        if not self.inferred[symbol - 1]:
            self.inferred[symbol - 1] = True
            self.n_inferred += 1

    def _propagate(self, symbol: int, sub: int) -> None:
        state, number, row_payload, degree_one = self.state, self.number, self.row_payload, self.degree_one
        while True:
            self._infer(symbol, sub)
            if self.lt_real_n == 0:
                return
            for i in self.rows_of.get(symbol, ()):
                if number[i] != 0 and symbol in state[i]:
                    row_payload[i] ^= sub
                    state[i].discard(symbol)
                    number[i] -= 1
                    if number[i] == 1:
                        heapq.heappush(degree_one, i)
            while degree_one and number[degree_one[0]] != 1:
                heapq.heappop(degree_one)
            if not degree_one:
                return
            i = degree_one[0]
            if len(state[i]) != 1:
                raise DecoderError(f"row {i + 1}: one symbol not yet inferred according to its count, {len(state[i])} in its set")
            symbol = next(iter(state[i]))
            sub = row_payload[i]

    def feed(self, bits: Sequence[int]) -> None:
        """A strand that passed the RS decoder (or a corrected one): its seed, its payload and the inference."""
        selection = self.symbols(strand_seed(bits))
        inferred, value = self.inferred, self.value
        if all(inferred[x - 1] for x in selection):
            return  # includes degree 0 (empty selection)
        self.observance += 1
        sub = strand_payload(bits, self.payload_bits)
        rest = []
        for x in selection:
            if inferred[x - 1]:
                sub ^= value[x - 1]
            else:
                rest.append(x)
        if len(rest) == 1:
            self._propagate(rest[0], sub)
        else:
            i = self.lt_real_n
            self.lt_real_n += 1
            self.state.append(set(rest))
            self.row_payload.append(sub)
            self.number.append(len(rest))
            for x in rest:
                self.rows_of.setdefault(x, []).append(i)
