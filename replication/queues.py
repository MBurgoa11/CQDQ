"""Statistics of Table S4: RS-corrected consensus strands of Cm, by number of bases changed.

Every consensus strand written by Cm is decoded with the inner RS decoder, 
without erasures. A corrected strand goes to queue U1 if the correction 
changed a single base and to U2 if it changed several bases; it is incorrect 
if it is not one of the encoding oligos, i.e. if its payload is not the XOR 
of the source symbols selected by its seed. All the strands of every file are 
counted, not only those that the decoder reads before the LT decoding is 
complete; the table sums them over all runs and sample sizes of each data set.

run.py --queues computes these columns (queue1_reads, queue1_incorrect,
queue2_reads, queue2_incorrect) for each sample size.
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

from common import QUEUE_COLUMNS
from pyrsdeco.codes import CODES, source_data
from pyrsdeco.consensus import read_strands
from pyrsdeco.lt import LTDecoder, bits_of_word, rs_word, strand_payload, strand_seed
from pyrsdeco.rs import rsdecoding

QUEUE_FIELDS = QUEUE_COLUMNS
_STATE: dict = {}


def _init(code_name: str, source: Path) -> None:
    code = CODES[code_name]
    data = source_data(source, code)
    _STATE.update(decoder=LTDecoder(code, data), data=data, expected={})


def _correct(bits) -> bool:
    decoder = _STATE["decoder"]
    seed = strand_seed(bits)
    if seed not in _STATE["expected"]:
        v = 0
        for x in decoder.symbols(seed):
            v ^= _STATE["data"][x - 1]
        _STATE["expected"][seed] = v
    return strand_payload(bits, decoder.format.payload_bits) == _STATE["expected"][seed]


def classify(path) -> dict[str, int]:
    f = _STATE["decoder"].format
    counts = dict.fromkeys(QUEUE_FIELDS, 0)
    for bits in read_strands(path, f.bases).bits:
        _, decoded, cnumerr = rsdecoding(rs_word(bits), f.strand_bytes, f.data_bytes, [0] * f.bases, False, False,
                                         f.fcr)
        if cnumerr in (1, 3):
            queue = "queue1" if cnumerr == 1 else "queue2"
            counts[f"{queue}_reads"] += 1
            counts[f"{queue}_incorrect"] += not _correct(bits_of_word(decoded))
    return counts


def classify_files(paths: list[Path], code_name: str, source: Path, processes: int = 1) -> list[dict[str, int]]:
    if processes <= 1:
        _init(code_name, source)
        return [classify(p) for p in paths]
    with Pool(processes, initializer=_init, initargs=(code_name, source)) as pool:
        return pool.map(classify, paths, chunksize=1)
