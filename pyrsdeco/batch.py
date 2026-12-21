"""Parallel clustering and decoding of many files.

Each file is processed independently, so the results do not depend on the
number of processes or on the order in which they finish.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Callable, Iterable

from .codes import Code, source_data
from .consensus import check_threshold, read_strands
from .lt import DecodingResult, LTDecoder

DECODERS = ("db", "dq")


@dataclass(frozen=True)
class DecoderSettings:
    """Decoding stage and code of a batch: decoder "db" or "dq"."""
    code: Code
    decoder: str = "dq"
    threshold: int = 0
    source: Path | None = None       # original file, to check the decoded data
    read_length: int | None = None   # keep only the strands of this length (default: the strand length)

    def __post_init__(self) -> None:
        if self.decoder not in DECODERS:
            raise ValueError(f"unknown decoder: {self.decoder!r} (options: {', '.join(DECODERS)})")
        check_threshold(self.threshold)

    @property
    def name(self) -> str:
        return "Db" if self.decoder == "db" else f"DQ{self.threshold}"

    def build(self) -> LTDecoder:
        data = None if self.source is None else source_data(self.source, self.code)
        return LTDecoder(self.code, data)


def decode_strands(decoder: LTDecoder, settings: DecoderSettings, path, return_values: bool = False
                   ) -> tuple[DecodingResult, int]:
    """Decodes one consensus file; returns the result and the number of strands used."""
    strands = read_strands(path, decoder.format.bases, settings.read_length)
    if settings.decoder == "db":
        result = decoder.decode_db(strands.bits, strands.pairs, return_values)
    else:
        result = decoder.decode_dq(strands.bits, strands.marks(settings.threshold), return_values)
    return result, len(strands.bits)


@dataclass
class FileResult:
    path: Path
    result: DecodingResult | None
    strands: int
    seconds: float
    error: str | None = None

    @property
    def code(self) -> int:
        """1 success, 2 all symbols inferred but wrong data, 0 not all inferred, -1 error."""
        return self.result.result if self.result else -1


_STATE: dict = {}


def _init(settings: DecoderSettings) -> None:
    _STATE.update(settings=settings, decoder=settings.build())


def _decode(path) -> FileResult:
    start = time.time()
    try:
        result, n = decode_strands(_STATE["decoder"], _STATE["settings"], path)
        return FileResult(Path(path), result, n, time.time() - start)
    except Exception as e:  # recorded; the other files go on
        return FileResult(Path(path), None, 0, time.time() - start, f"{type(e).__name__}: {e}")


def decode_files(paths: Iterable, settings: DecoderSettings, processes: int = 1,
                 on_done: Callable[[FileResult], None] | None = None) -> list[FileResult]:
    """Decodes the files and returns their results in the same order as paths."""
    paths = [Path(p) for p in paths]
    results: dict[Path, FileResult] = {}
    if processes <= 1:
        _init(settings)
        iterator = map(_decode, paths)
        pool = None
    else:
        pool = Pool(processes, initializer=_init, initargs=(settings,))
        iterator = pool.imap_unordered(_decode, paths)
    try:
        for r in iterator:
            results[r.path] = r
            if on_done:
                on_done(r)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return [results[p] for p in paths]


def cluster_files(tasks: list[tuple], processes: int = 1,
                  on_done: Callable[[tuple], None] | None = None) -> list[tuple]:
    """Runs clustering.cluster_task on each task (reads, output, method, length, add_quality, discard)."""
    from .clustering import cluster_task
    out = []
    if processes <= 1:
        iterator = map(cluster_task, tasks)
        pool = None
    else:
        pool = Pool(processes)
        iterator = pool.imap_unordered(cluster_task, tasks)
    try:
        for r in iterator:
            out.append(r)
            if on_done:
                on_done(r)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out
