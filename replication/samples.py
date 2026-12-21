"""Random samples of reads used in the experiments of the paper.

    python samples.py DATASET [DATASET ...] [--sizes N ...] [--config paths.toml]

writes {work}/{dataset}/{size}/reads/run{i}.fastq, i = 1..50 (1..200 for
iibce_full; run.py calls it when the samples are missing).

jeong_cons, jeong_uncons, iibce
    Each sample is a list of positions (0-based) of records of the full FASTQ file
    (for the Jeong et al. data sets, the file of merged reads), stored in
    samples/{dataset}/positions_{size}.csv.gz: one row per run, with the positions
    in the order of the sample (the samples of Jeong et al. contain some repeated
    records). Every record is copied verbatim from the full file.
iibce_full
    Each sample draws `size` records uniformly without replacement from the full
    IIBCE FASTQ file, with Python's random seeded with "0/clemente/{size}/{i - 1}",
    and copies them verbatim in the order of the draw.
gimpel_H{r}, gimpel_L{r}
    All the reads of the fountain_medium design in the folder {bestcase,worstcase}/Cov{r}
    of 07_PoolExperiments (dt4dds-benchmark_notebooks) are rebuilt with their
    quality scores (see gimpel_reads.py and samples/{dataset}/read_ids.txt.gz), and
    each sample draws `size` of them uniformly without replacement, with Python's
    random seeded with "0/{folder}/{size}/{i - 1}". Reads of any length are drawn;
    afterwards only the 129-nt reads are kept, trimmed to the 120 nt of the oligo
    (without the padding and the index), so a sample of n reads keeps somewhat
    fewer than n.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import mmap
import random
import sys
from array import array
from pathlib import Path

from common import HERE, Dataset, Paths, expand_datasets, gimpel_read_ids, load_paths

SHA256 = {
    "jeong_cons": "3a779b0bd73d908a8d08265f724a862367326b58db967845bbfc7d034fd6c272",
    "jeong_uncons": "a753d8da165ecf72745f1a671234cafb01429c24037b411c63e5638409d5f70f",
    "iibce": "25c315ed547611c79afe82004ef539b7e6767d9930388d3e7e5a965f5128d5d0",
}
GIMPEL_READ_LENGTH, GIMPEL_LENGTH, GIMPEL_SEED = 129, 120, 0


def sample_path(paths: Paths, dataset: Dataset, size: int, run: int) -> Path:
    return paths.work / dataset.name / str(size) / "reads" / f"run{run}.fastq"


def _check_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != expected:
        print(f"WARNING: {path} does not have the expected sha256 ({expected})", file=sys.stderr)


def _positions(dataset: Dataset, size: int) -> list[tuple[int, list[int]]]:
    csv.field_size_limit(1 << 30)
    with gzip.open(HERE / "samples" / dataset.name / f"positions_{size}.csv.gz", "rt", newline="") as f:
        return [(int(r["run"]), [int(p) for p in r["positions"].split()]) for r in csv.DictReader(f)]


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def _record_starts(m: mmap.mmap) -> array:
    """Where each record (4 lines) of a FASTQ file starts, plus the end of the file."""
    lines = array("Q", [0])
    p = m.find(b"\n")
    while p >= 0:
        lines.append(p + 1)
        p = m.find(b"\n", p + 1)
    if lines[-1] != len(m):
        lines.append(len(m))
    if (len(lines) - 1) % 4:
        raise SystemExit(f"{len(lines) - 1} lines is not a multiple of 4")
    return lines[::4]


def seed_samples(paths: Paths, dataset: Dataset, sizes: list[int]) -> None:
    """Samples of iibce_full: records drawn from the full FASTQ file with the seeds of the paper."""
    full = getattr(paths, dataset.code)
    _check_sha256(full, SHA256[dataset.code])
    with open(full, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        start = _record_starts(m)
        records = len(start) - 1
        for size in sizes:
            if size > records:
                raise SystemExit(f"{dataset.name}: {size} reads requested and there are {records}")
            for run in range(1, dataset.runs + 1):
                rng = random.Random(f"{dataset.seed}/{size}/{run - 1}")
                _write(sample_path(paths, dataset, size, run),
                       b"".join(m[start[k]:start[k + 1]] for k in rng.sample(range(records), size)))
            print(f"{dataset.name} {size}: {dataset.runs} samples", flush=True)


def positions_samples(paths: Paths, dataset: Dataset, sizes: list[int]) -> None:
    """Samples of jeong_cons, jeong_uncons and iibce: the records of the full FASTQ file at the stored positions."""
    full = getattr(paths, dataset.name)
    _check_sha256(full, SHA256[dataset.name])
    with open(full, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        start = array("Q", [0])  # start[k]: where record k (4 lines) starts; filled up to the positions used

        def record(k: int) -> bytes:
            while len(start) <= k + 1:
                p = start[-1]
                if p >= len(m):
                    raise SystemExit(f"{full}: there is no record {k} (0-based)")
                for _ in range(4):
                    q = m.find(b"\n", p)
                    p = len(m) if q < 0 else q + 1
                start.append(p)
            return m[start[k]:start[k + 1]]

        for size in sizes:
            for run, positions in _positions(dataset, size):
                _write(sample_path(paths, dataset, size, run), b"".join(record(k) for k in positions))
            print(f"{dataset.name} {size}: {dataset.runs} samples", flush=True)


def gimpel_samples(paths: Paths, dataset: Dataset, sizes: list[int]) -> None:
    from gimpel_reads import all_reads
    reads = all_reads(paths.gimpel_folder(dataset), gimpel_read_ids(dataset))
    for size in sizes:
        if size > len(reads):
            raise SystemExit(f"{dataset.name}: {size} reads requested and there are {len(reads)}")
        kept = []
        for run in range(1, dataset.runs + 1):
            rng = random.Random(f"{GIMPEL_SEED}/{dataset.gimpel_folder}/{size}/{run - 1}")
            chosen = [reads[k] for k in rng.sample(range(len(reads)), size)]
            records = [b"@%s%s\n%s\n+\n%s\n" % (ident, b" rc" if rev else b"", s[:GIMPEL_LENGTH], q[:GIMPEL_LENGTH])
                       for ident, s, q, rev in chosen if len(s) == GIMPEL_READ_LENGTH]
            _write(sample_path(paths, dataset, size, run), b"".join(records))
            kept.append(len(records) / size)
        print(f"{dataset.name} {size}: {dataset.runs} samples ({100 * min(kept):.1f}-{100 * max(kept):.1f} % of the "
              f"reads have {GIMPEL_READ_LENGTH} nt)", flush=True)


def make_samples(paths: Paths, dataset: Dataset, sizes: list[int]) -> None:
    """Writes the samples of the given sizes that are not already there."""
    missing = [n for n in sizes
               if not all(sample_path(paths, dataset, n, i).exists() for i in range(1, dataset.runs + 1))]
    if not missing:
        return
    if dataset.seed:
        seed_samples(paths, dataset, missing)
    elif dataset.code in ("jeong", "iibce"):
        positions_samples(paths, dataset, missing)
    else:
        gimpel_samples(paths, dataset, missing)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="data sets (all, gimpel_H, gimpel_L or a name)")
    ap.add_argument("--sizes", type=int, nargs="+", help="sample sizes (default: all those of the paper)")
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    for d in expand_datasets(args.datasets):
        sizes = args.sizes or list(d.sizes)
        bad = sorted(set(sizes) - set(d.sizes))
        if bad and d.stored_samples:
            raise SystemExit(f"{d.name}: there are no stored samples of size {bad}")
        make_samples(paths, d, sizes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
