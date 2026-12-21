"""Parameters of the LT + RS codes of each data set, strand format and source data.

A strand (oligo) carries 4 bytes of seed, a payload of `payload_bytes` bytes and
2 bytes of Reed-Solomon parity, each byte written as 4 bases (A 00, C 01, G 10,
T 11, most significant bits first). The seed selects, through the encoder's
random number generator and the robust soliton distribution, the source
symbols whose XOR is the payload.

Presets (option --code), each with the generator and degree distribution of its data sets:
  jeong   Jeong et al. (2021), constrained and unconstrained data sets: K = 16050,
          c = 0.025, delta = 0.001, 32-byte payload (152 nt), RS roots alpha and
          alpha^2 (fcr = 1).
  iibce   IIBCE data set: K = 1072, otherwise as jeong.
  gimpel  Gimpel et al. (2026) data sets: K = 726, c = 0.025, delta = 0.1, 24-byte
          payload (120 nt), RS roots 1 and alpha (fcr = 0).

The source data are read from the original file (bytes, most significant bit
first) and split into K symbols of 8 * payload_bytes bits. When the file is
shorter than K symbols, the encoders pad it: for jeong and iibce with random bits
(randi(2) - 1 with the generator of the data set initialized with seed 10), for
gimpel with zeros.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

SEED_BITS = 32
RS_PARITY_BYTES = 2
PADDING_SEED = 10  # seed of the generator that pads the source data (jeong, iibce)


@dataclass(frozen=True)
class StrandFormat:
    """Strand layout: payload bytes and first root of the RS generator (fcr).

    The seed always takes SEED_BITS bits and the parity RS_PARITY_BYTES bytes: the
    syndrome of the original decoder only works with 2 parity bytes.
    """
    payload_bytes: int = 32
    fcr: int = 1

    def __post_init__(self) -> None:
        if self.payload_bytes < 1:
            raise ValueError(f"the payload must have at least 1 byte (got {self.payload_bytes})")
        if self.fcr not in (0, 1):
            raise ValueError(f"fcr must be 0 or 1 (got {self.fcr})")

    @property
    def payload_bits(self) -> int:    # LT_L
        return 8 * self.payload_bytes

    @property
    def strand_bytes(self) -> int:    # n of the RS code
        return SEED_BITS // 8 + self.payload_bytes + RS_PARITY_BYTES

    @property
    def data_bytes(self) -> int:      # k of the RS code
        return self.strand_bytes - RS_PARITY_BYTES

    @property
    def strand_bits(self) -> int:
        return 8 * self.strand_bytes

    @property
    def bases(self) -> int:           # strand length in nucleotides
        return 4 * self.strand_bytes


@dataclass(frozen=True)
class Code:
    """LT + RS code: encoder generator, number of source symbols, robust soliton parameters and format."""
    rng: str = "jeong"
    K: int = 16050
    c: float = 0.025
    delta: float = 0.001
    payload_bytes: int = 32
    rs_fcr: int = 1

    @property
    def format(self) -> StrandFormat:
        return StrandFormat(self.payload_bytes, self.rs_fcr)

    def replace(self, **changes) -> "Code":
        return dataclasses.replace(self, **{k: v for k, v in changes.items() if v is not None})


CODES = {
    "jeong": Code(),
    "iibce": Code(rng="iibce", K=1072),
    "gimpel": Code(rng="gimpel", K=726, c=0.025, delta=0.1, payload_bytes=24, rs_fcr=0),
}


def file_bits(path) -> list[int]:
    """The bits of a binary file, each byte with its most significant bit first."""
    return [(b >> (7 - t)) & 1 for b in Path(path).read_bytes() for t in range(8)]


def source_data(path, code: Code) -> list[int]:
    """The source data: K symbols of 8 * payload_bytes bits (as integers), padded as the encoder did."""
    from .soliton import GENERATORS
    bits = file_bits(path)
    L = code.format.payload_bits
    g = None if code.rng == "gimpel" else GENERATORS[code.rng](PADDING_SEED)
    rows = []
    for i in range(code.K):
        row = 0
        for j in range(L):
            idx = i * L + j
            b = bits[idx] if idx < len(bits) else (0 if g is None else g.randi(2) - 1)
            row = (row << 1) | b
        rows.append(row)
    return rows
