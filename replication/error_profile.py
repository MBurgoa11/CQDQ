"""Error profile of the IIBCE data set: Tables S1, S2 and S3 (Supplementary Section S4).

    python error_profile.py [--processes P] [--config paths.toml]

Aligns every read of the IIBCE FASTQ file against the encoding oligos (data/iibce_oligos.txt, see
align.py) and writes:

  results/table_S1.csv  reads, aligned and not aligned, and, among the aligned ones, exact and with
                        errors. Row "full": all the reads (Table S1). Row "pool": the 10,000 reads of
                        the reduced data set of Table 3 (the reads of the stored samples of iibce),
                        whose column with_indels gives the share of reads with indels cited in the
                        discussion of Table 3.
  results/table_S2.csv  for each quality score q: correct bases and total bases with quality q in the
                        aligned reads (all their bases, also those after the end of the alignment), the
                        empirical probability that a base with quality q is correct and the probability
                        of a correct base according to the Phred scale, 1 - 10^(-q/10).
  results/table_S3.csv  substitutions, insertions and deletions in the aligned reads, oligo bases covered
                        by the alignments and the rate of each error type (in percentage of the covered
                        bases).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

from align import MAX_DISTANCE, align, fastq_records
from common import DATASETS, HERE, load_paths
from ideal import load_oligos

RESULTS = HERE / "results"


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"written {path}")


def pool_reads() -> np.ndarray:
    """Positions (0-based records of the IIBCE FASTQ file) of the reads of the stored samples of iibce."""
    reads = set()
    for size in DATASETS["iibce"].sizes:
        with gzip.open(HERE / "samples" / "iibce" / f"positions_{size}.csv.gz", "rt") as f:
            next(f)
            for line in f:
                reads.update(int(x) for x in line.split(",", 1)[1].split())
    return np.array(sorted(reads))


def counts(res: np.ndarray) -> list[int]:
    aligned = (res[:, 0] >= 0) & (res[:, 1] <= MAX_DISTANCE)
    a = res[aligned]
    return [len(res), int(aligned.sum()), int((~aligned).sum()), int((a[:, 1] == 0).sum()), int((a[:, 1] > 0).sum()),
            int(((a[:, 3] > 0) | (a[:, 4] > 0)).sum())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    oligos = load_oligos(paths.oligos(DATASETS["iibce"]))
    start_time = time.time()
    with open(paths.iibce, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        buf = np.frombuffer(m, np.uint8)
        start, length, quality = fastq_records(buf)
        res, hist = align(buf, start, length, oligos, args.processes, quality)
        del buf
    print(f"{paths.iibce}: {len(res)} reads aligned against {len(oligos)} oligos in {time.time() - start_time:.0f} s")

    RESULTS.mkdir(exist_ok=True)
    header = ["reads_set", "reads", "aligned", "not_aligned", "exact", "with_errors", "with_indels"]
    write_csv(RESULTS / "table_S1.csv", header, [["full", *counts(res)], ["pool", *counts(res[pool_reads()])]])

    rows = []
    for q in range(hist.shape[1]):
        total, correct = int(hist[0, q]), int(hist[1, q])
        if total:
            rows.append([q, correct, total, f"{correct / total:.8f}", f"{1 - 10 ** (-q / 10):.8f}"])
    write_csv(RESULTS / "table_S2.csv", ["q", "correct", "total", "p_correct", "p_correct_phred"], rows)

    a = res[(res[:, 0] >= 0) & (res[:, 1] <= MAX_DISTANCE)]
    sub, ins, dele, covered = (int(a[:, c].sum()) for c in (2, 3, 4, 5))
    write_csv(RESULTS / "table_S3.csv",
              ["substitutions", "insertions", "deletions", "covered_bases", "substitution_rate_pct",
               "insertion_rate_pct", "deletion_rate_pct"],
              [[sub, ins, dele, covered, *(f"{100 * x / covered:.4f}" for x in (sub, ins, dele))]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
