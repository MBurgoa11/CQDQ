"""Ideal decoder of Table S2: the reads are mapped to the encoding oligos instead of being clustered.

Each read is compared with every encoding oligo (data/{code}_oligos.txt) by the number of RS
symbols (groups of 4 bases) in which they differ. If its nearest oligo differs in fewer than 3
symbols (MAX_SYMBOLS = 2), the read is replaced by that oligo; otherwise it is discarded. The
oligos are written in the order of the reads, one per line, and D_Q0 decodes them as they are
(run.py, algorithm Ideal). It needs the set of encoding oligos, so it is not available in practice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MAX_SYMBOLS = 2
SYMBOL_BASES = 4
CHUNK = 256  # reads compared at a time


def load_oligos(path: Path) -> np.ndarray:
    """The encoding oligos as an array of bytes (one row per oligo, in the order of the file)."""
    lines = [x.strip() for x in Path(path).read_bytes().splitlines() if x.strip()]
    if len({len(x) for x in lines}) != 1:
        raise ValueError(f"{path}: the oligos do not all have the same length")
    return np.frombuffer(b"".join(lines), np.uint8).reshape(len(lines), -1)


def _sequences(path: Path) -> list[bytes]:
    """Sequences of a FASTQ file, in order."""
    lines = Path(path).read_bytes().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) % 4:
        raise ValueError(f"{path}: {len(lines)} lines is not a multiple of 4")
    return [x.strip() for x in lines[1::4]]


def nearest_oligos(reads: list[bytes], oligos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each read: index of its nearest oligo in RS symbols (the first one if several) and the number
    of symbols in which they differ (-1 and a large distance for reads of another length)."""
    length = oligos.shape[1]
    symbols = oligos.reshape(len(oligos), -1, SYMBOL_BASES)
    index = np.full(len(reads), -1, np.int64)
    distance = np.full(len(reads), length, np.int64)
    exact = {bytes(o): k for k, o in enumerate(oligos)}
    pending = []
    for r, s in enumerate(reads):
        k = exact.get(s)
        if k is not None:
            index[r], distance[r] = k, 0
        elif len(s) == length:
            pending.append(r)
    for start in range(0, len(pending), CHUNK):
        rows = pending[start:start + CHUNK]
        block = np.frombuffer(b"".join(reads[r] for r in rows), np.uint8).reshape(len(rows), -1, SYMBOL_BASES)
        differ = (block[:, None] != symbols[None]).any(axis=3).sum(axis=2)
        index[rows] = differ.argmin(axis=1)
        distance[rows] = differ.min(axis=1)
    return index, distance


def write_strands(sample: Path, out: Path, oligos: np.ndarray) -> tuple[int, int]:
    """Writes the oligos of the reads of the sample within MAX_SYMBOLS symbols, one per line, in the order
    of the reads; returns the numbers of reads kept and discarded."""
    reads = _sequences(sample)
    index, distance = nearest_oligos(reads, oligos)
    kept = index[distance <= MAX_SYMBOLS]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(b"".join(bytes(oligos[k]) + b"\n" for k in kept))
    tmp.replace(out)
    return len(kept), len(reads) - len(kept)
