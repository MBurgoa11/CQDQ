"""Strands of Cq decoded by D_Q20 and D_Q0 on the full IIBCE data set: Table S6 (Supplementary Section S6).

    python strands.py [--processes P] [--config paths.toml] [--clean]

For each sample size of iibce_full (Table S5, 200 runs each), every consensus strand written by the
clustering Cq is decoded by the inner RS decoder as D_Q0 does (error correction only) and as D_Q20 does
(the bytes with bases of quality at most 20 among the two least reliable ones are erased), and is
aligned against the encoding oligos as in Section S4 (align.py). Only the strands read by the decoders
are counted: those read before the LT decoding is complete, which are the same for CqDQ0 and CqDQ20
(column strands_read of their per-run results; the decodings and the clustering are run if needed).

Strand types: without indels or with indels (aligned to an oligo at edit distance at most 30, with no
insertion or deletion in the alignment or with some) and no oligo identified (not aligned). A strand is
incorrect if it differs from its oligo (always, if no oligo is identified). The RS decoder discards a
strand (cnumerr 2) or corrects it (cnumerr 1 or 3): correctly if the result is its oligo (if no oligo is
identified, one of the encoding oligos), and miscorrects it otherwise. For the incorrect strands, the
table counts those corrected correctly by CqDQ20 but not by CqDQ0 (and, of them, those discarded and
those miscorrected by CqDQ0), those discarded by CqDQ0 and miscorrected by CqDQ20, and those corrected
correctly by CqDQ0 and miscorrected by CqDQ20.

Writes {work}/iibce_full/{size}/results/strands.csv for each sample size (resumable) and
results/table_S6.csv: one row per sample size and strand type, and the totals over all sample sizes
(sample_size "total"), which are Table S6.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from align import MAX_DISTANCE, align_strands
from common import DATASETS, HERE, load_paths
from ideal import load_oligos
from pyrsdeco.codes import CODES
from pyrsdeco.consensus import BASES, erasure_marks, read_strands
from pyrsdeco.lt import rs_word
from pyrsdeco.rs import rsdecoding
from run import consensus_path, folder, run_algorithm, run_clusterings
from samples import make_samples

DATASET = DATASETS["iibce_full"]
THRESHOLD = 20  # erasure threshold of D_Q20
TYPES = ["without_indels", "with_indels", "no_oligo_identified"]
COLUMNS = ["strands", "incorrect", "dq20_correct_dq0_not", "of_which_dq0_discarded", "of_which_dq0_miscorrected",
           "dq0_discarded_dq20_miscorrected", "dq0_correct_dq20_miscorrected"]
FORMAT = CODES[DATASET.code].format


def decode(task: tuple[Path, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first `read` strands of a consensus file: their bases, the words returned by the RS decoder
    (symbols in strand order, -1 if discarded) and its cnumerr, without (row 0) and with erasures (row 1)."""
    path, read = task
    s = read_strands(path, FORMAT.bases)
    bits = np.array(s.bits[:read], np.uint8).reshape(read, FORMAT.bases, 2)
    bases = np.frombuffer(BASES, np.uint8)[2 * bits[:, :, 0] + bits[:, :, 1]]
    marks = erasure_marks(s.qualities[:read], THRESHOLD)
    words = np.full((2, read, FORMAT.strand_bytes), -1, np.int16)
    cnumerr = np.empty((2, read), np.int8)
    for h, b in enumerate(s.bits[:read]):
        w = rs_word(b)
        for k, q in enumerate(([0] * FORMAT.bases, marks[h][::-1].tolist())):
            _, decoded, cnumerr[k, h] = rsdecoding(w, FORMAT.strand_bytes, FORMAT.data_bytes, q, True, False, FORMAT.fcr)
            if cnumerr[k, h] != 2:
                words[k, h] = (w if cnumerr[k, h] == 0 else decoded)[::-1]
    return bases, words, cnumerr


def strands_read(paths, size: int, algorithm: str) -> list[int]:
    with open(folder(paths, DATASET, size) / "results" / f"{algorithm}.csv", newline="") as f:
        return [int(r["strands_read"]) for r in csv.DictReader(f)]


def classify(paths, size: int, oligos: np.ndarray, processes: int) -> dict[str, list[int]]:
    runs = range(1, DATASET.runs + 1)
    if not all(consensus_path(paths, DATASET, size, "Cq", i).exists() for i in runs):
        make_samples(paths, DATASET, [size])
        run_clusterings(paths, DATASET, size, ["Cq"], processes)
    for algorithm in ("CqDQ0", "CqDQ20"):
        run_algorithm(paths, DATASET, size, algorithm, processes)
    read = [min(a, b) for a, b in zip(strands_read(paths, size, "CqDQ0"), strands_read(paths, size, "CqDQ20"))]
    with Pool(processes) as pool:
        out = pool.map(decode, [(consensus_path(paths, DATASET, size, "Cq", i), read[i - 1]) for i in runs])
    bases = np.concatenate([o[0] for o in out])
    words = np.concatenate([o[1] for o in out], axis=1)
    cnumerr = np.concatenate([o[2] for o in out], axis=1)

    oligo_words = (np.searchsorted(np.frombuffer(BASES, np.uint8), oligos).reshape(len(oligos), -1, 4)
                   * [64, 16, 4, 1]).sum(axis=2).astype(np.int16)
    res = align_strands(bases, oligos, processes)
    aligned = (res[:, 0] >= 0) & (res[:, 1] <= MAX_DISTANCE)
    oligo = np.maximum(res[:, 0], 0)
    kind = np.where(~aligned, 2, np.where((res[:, 3] > 0) | (res[:, 4] > 0), 1, 0))
    incorrect = (bases != oligos[oligo]).any(axis=1) | ~aligned
    right = (words == oligo_words[oligo]).all(axis=2)
    design = {w.tobytes() for w in oligo_words}
    for h in np.flatnonzero(~aligned):
        for k in range(2):
            right[k, h] = words[k, h].tobytes() in design
    corrects = (cnumerr == 1) | (cnumerr == 3)
    dq0_right, dq20_right = corrects & right & incorrect
    dq0_wrong, dq20_wrong = corrects & ~right & incorrect
    dq0_discarded = cnumerr[0] == 2
    selected = [np.ones(len(bases), bool), incorrect, dq20_right & (dq0_discarded | dq0_wrong),
                dq20_right & dq0_discarded, dq20_right & dq0_wrong, dq20_wrong & dq0_discarded, dq20_wrong & dq0_right]
    return {t: [int((s & (kind == k)).sum()) for s in selected] for k, t in enumerate(TYPES)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    ap.add_argument("--clean", action="store_true",
                    help="delete the samples and consensus files of each sample size when it is finished")
    args = ap.parse_args()
    paths = load_paths(args.config)
    oligos = load_oligos(paths.oligos(DATASET))
    table = {}
    for size in DATASET.sizes:
        out = folder(paths, DATASET, size) / "results" / "strands.csv"
        if not out.exists():
            counts = classify(paths, size, oligos, args.processes)
            tmp = out.with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["strand_type", *COLUMNS])
                w.writerows([t, *counts[t]] for t in TYPES)
            tmp.replace(out)
            print(f"{DATASET.name} {size}: {sum(c[0] for c in counts.values())} strands read", flush=True)
        if args.clean:
            for sub in ("reads", "Cq"):
                shutil.rmtree(folder(paths, DATASET, size) / sub, ignore_errors=True)
        with open(out, newline="") as f:
            table[size] = {r["strand_type"]: [int(r[c]) for c in COLUMNS] for r in csv.DictReader(f)}

    rows = []
    for size in [*DATASET.sizes, "total"]:
        counts = table[size] if size != "total" else {
            t: [sum(x) for x in zip(*(table[n][t] for n in DATASET.sizes))] for t in TYPES}
        rows += [[size, t, *counts[t]] for t in TYPES]
        rows.append([size, "total", *(sum(x) for x in zip(*counts.values()))])
    path = HERE / "results" / "table_S6.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sample_size", "strand_type", *COLUMNS])
        w.writerows(rows)
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
