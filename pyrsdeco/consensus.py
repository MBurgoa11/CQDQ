"""Consensus FASTQ: the output of the clustering stage and the input of the decoding stage.

The clustering stage writes one record per consensus strand, in the order in
which they are fed to the decoder:

    @{strand number} size={reads in the cluster}[ tie]
    bases (A, C, G, T)
    +
    Phred+33 quality of each base

With the quality and majority clusterings, the quality of a base is the
smallest integer Q with p <= 1 - 10^(-Q/10), where p is its posterior
probability in the consensus, capped at MAX_QUALITY = 40. Thus, for an integer
threshold Q from 0 to 39, "quality <= Q" is exactly "p <= 1 - 10^(-Q/10)". At
the cap, 40, all bases are below the threshold, so the two bytes with the
lowest-quality bases are marked in every strand. The base clustering keeps the
input quality of each read and marks with "tie" the strands of the clusters
without consensus, which are written read by read.

The decoder maps each base to two bits (A 00, C 01, G 10, T 11) and, with
DQt, marks the bases with quality <= t within the (at most) two bytes that
contain the least reliable bases (erasure_marks).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_QUALITY = 40
MAX_THRESHOLD = MAX_QUALITY  # with the cap as threshold, two bytes are marked in every strand
BASES = b"ACGT"


def success_probability(q: float) -> float:
    """Probability that a base with Phred quality q is correct."""
    return 1.0 - 10.0 ** (q / -10.0)


_THRESHOLDS = np.array([success_probability(q) for q in range(MAX_QUALITY + 1)])


def check_threshold(t) -> int:
    if isinstance(t, bool) or int(t) != t or not 0 <= t <= MAX_THRESHOLD:
        raise ValueError(f"the quality threshold must be an integer from 0 to {MAX_THRESHOLD} (got {t})")
    return int(t)


def integer_qualities(probabilities: np.ndarray) -> np.ndarray:
    """Smallest integer Q with p <= success_probability(Q), capped at MAX_QUALITY."""
    q = np.searchsorted(_THRESHOLDS, np.asarray(probabilities, dtype=np.float64), side="left")
    return np.minimum(q, MAX_QUALITY).astype(np.int64)


# ------------------------------------------------------------------ erasure marks

def _least_reliable_byte(quality: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """For each strand, byte (0-based) of the last candidate base with the lowest quality; -1 if none."""
    masked = np.where(candidate, quality, np.iinfo(np.int64).max)
    minimum = masked.min(axis=1)
    is_min = (masked == minimum[:, None])[:, ::-1]
    position = quality.shape[1] - 1 - is_min.argmax(axis=1)
    return np.where(candidate.any(axis=1), position // 4, -1)


def erasure_marks(qualities: np.ndarray, t: int) -> np.ndarray:
    """Marks (1) the bases with quality <= t within the two least reliable bytes of each strand."""
    t = check_threshold(t)
    quality = np.asarray(qualities, dtype=np.int64)
    byte = np.arange(quality.shape[1]) // 4
    candidate = quality <= t
    byte1 = _least_reliable_byte(quality, candidate)
    byte2 = _least_reliable_byte(quality, candidate & (byte[None, :] != byte1[:, None]))
    chosen = (byte[None, :] == byte1[:, None]) | (byte[None, :] == byte2[:, None])
    return (candidate & chosen).astype(np.uint8)


# ------------------------------------------------------- writing and reading

def fastq_text(bases: np.ndarray, qualities: np.ndarray, sizes: np.ndarray,
               tie: np.ndarray | None = None) -> str:
    """bases: ASCII codes (strands, length); qualities: integers from 0 to MAX_QUALITY.
    tie: strands written separately because their cluster has no consensus."""
    quality = np.asarray(qualities)
    if quality.size and (quality.min() < 0 or quality.max() > MAX_QUALITY):
        raise ValueError(f"qualities outside 0..{MAX_QUALITY}")
    quality_text = (quality + 33).astype(np.uint8)
    lines = []
    for h in range(bases.shape[0]):
        mark = " tie" if tie is not None and tie[h] else ""
        lines += [f"@{h + 1} size={int(sizes[h])}{mark}", bases[h].tobytes().decode("ascii"), "+",
                  quality_text[h].tobytes().decode("ascii")]
    return "".join(line + "\n" for line in lines)


def tie_pairs(sizes, tie) -> list[int]:
    """Pair marks: 1 and 2 on the two strands of each cluster of 2 reads
    without consensus (written separately, one after the other), 0 on the rest."""
    pairs = []
    following = 1
    for s, t in zip(sizes, tie):
        if t and s == 2:
            pairs.append(following)
            following = 3 - following
        else:
            pairs.append(0)
            following = 1
    return pairs


_BITS = np.zeros((256, 2), np.int64)
for _b, _bits in zip(BASES, ((0, 0), (0, 1), (1, 0), (1, 1))):
    _BITS[_b] = _bits


def strand_bits(bases: np.ndarray) -> list[list[int]]:
    """The strands as lists of bits (2 per base), as the decoder reads them."""
    return _BITS[bases].reshape(bases.shape[0], -1).tolist()


@dataclass
class Strands:
    """The strands of a file, ready for the decoder."""
    bits: list[list[int]]
    qualities: np.ndarray | None  # (strands, bases) Phred qualities, None for a file without qualities
    pairs: list[int]              # tie_pairs, for DecoderBase
    total: int                    # records in the file, of any length

    def marks(self, t: int) -> list[int]:
        """Erasure marks of all strands, concatenated (all zero without qualities)."""
        if self.qualities is None:
            return [0] * (len(self.bits[0]) // 2 * len(self.bits) if self.bits else 0)
        return erasure_marks(self.qualities, t).reshape(-1).tolist()


def read_strands(path, bases: int, read_length: int | None = None) -> Strands:
    """Reads a consensus FASTQ (or a text file with one sequence per line, without qualities).

    Only the strands of read_length bases (by default, `bases`) made of A, C, G and T are kept,
    and only their first `bases` bases are used."""
    read_length = read_length or bases
    if read_length < bases:
        raise ValueError(f"the read length ({read_length}) cannot be smaller than the strand length ({bases})")
    lines = Path(path).read_bytes().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    fastq = bool(lines) and lines[0].startswith(b"@")
    if fastq:
        if len(lines) % 4:
            raise ValueError(f"{path}: {len(lines)} lines is not a multiple of 4")
        sequences, qualities = [x.strip() for x in lines[1::4]], [x.strip() for x in lines[3::4]]
        headers = [x.split()[1:] for x in lines[0::4]]
        sizes = [next((int(w[5:]) for w in h if w.startswith(b"size=")), 0) for h in headers]
        pairs = tie_pairs(sizes, [b"tie" in h for h in headers])
    else:
        sequences = [x.strip() for x in lines if x.strip()]
        qualities, pairs = None, [0] * len(sequences)
    valid = frozenset(BASES)
    kept = [i for i, s in enumerate(sequences) if len(s) == read_length and set(s) <= valid]
    array = np.frombuffer(b"".join(sequences[i][:bases] for i in kept), np.uint8).reshape(-1, bases)
    quality = None
    if qualities is not None:
        quality = (np.frombuffer(b"".join(qualities[i][:bases] for i in kept), np.uint8)
                   .reshape(-1, bases).astype(np.int64) - 33)
    return Strands(strand_bits(array), quality, [pairs[i] for i in kept], len(sequences))
