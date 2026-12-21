"""Runs the decoding experiments of the paper and writes their results to the results CSV.

    python run.py DATASET [DATASET ...] [--sizes N ...] [--algorithms paper | NAME ...]
                  [--queues] [--processes P] [--results results/results.csv] [--clean]

For each data set and sample size: writes the random samples of the runs
(samples.py; 50 runs, 200 for iibce_full), runs the clustering stages needed by
the requested algorithms, decodes every sample with each algorithm and stores
the number of successful runs in the results CSV, in the row (data set, sample
size) and the column of the algorithm. With --queues it also classifies the
RS-corrected consensus strands of Cm (Table S4). Everything is resumable: the
samples, consensus files and per-run results already in the work folder are
not computed again.

Algorithms: CbDb, Cb-Db, CmDb, CmDQ0, CqDQ0 ... CqDQ40, and Ideal (reads mapped
to the encoding oligos and decoded with D_Q0, see ideal.py; IIBCE data sets only).

Work folder (paths.toml), for each data set and sample size:
  {work}/{dataset}/{size}/reads/run{i}.fastq           samples
  {work}/{dataset}/{size}/{Cb,Cb-,Cm,Cq}/run{i}.fastq  consensus strands
  {work}/{dataset}/{size}/Ideal/run{i}.txt             oligos of the Ideal decoder
  {work}/{dataset}/{size}/results/{algorithm}.csv      per-run results (1 success, 2 wrong data,
                                                       0 not all symbols inferred, -1 error)
  {work}/{dataset}/{size}/results/queues.csv           per-run queue statistics
With --clean, the samples and consensus files of a sample size are deleted once all its results
are written (they can be generated again).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

from common import (ALGORITHMS, QUEUE_COLUMNS, RESULTS, Dataset, Paths, expand_algorithms, expand_datasets,
                    load_paths, update_results)
from pyrsdeco.batch import DecoderSettings, cluster_files, decode_files
from pyrsdeco.codes import CODES
from samples import make_samples, sample_path

CLUSTERINGS = {"Cb": "base", "Cb-": "base", "Cm": "majority", "Cq": "quality"}
STAGES = [*CLUSTERINGS, "Ideal"]  # stages that turn the reads of a sample into strands


def folder(paths: Paths, dataset: Dataset, size: int) -> Path:
    return paths.work / dataset.name / str(size)


def consensus_path(paths: Paths, dataset: Dataset, size: int, clustering: str, run: int) -> Path:
    suffix = "txt" if clustering == "Ideal" else "fastq"
    return folder(paths, dataset, size) / clustering / f"run{run}.{suffix}"


def run_ideal(paths: Paths, dataset: Dataset, size: int) -> None:
    from ideal import load_oligos, write_strands
    source = paths.oligos(dataset)
    if not source.exists():
        raise SystemExit(f"{dataset.name}: the Ideal decoder needs the encoding oligos ({source})")
    oligos = load_oligos(source)
    start, kept, discarded = time.time(), 0, 0
    for i in range(1, dataset.runs + 1):
        out = consensus_path(paths, dataset, size, "Ideal", i)
        if not out.exists():
            k, d = write_strands(sample_path(paths, dataset, size, i), out, oligos)
            kept, discarded = kept + k, discarded + d
    print(f"{dataset.name} {size}: reads mapped to the oligos ({kept} kept, {discarded} discarded) in "
          f"{time.time() - start:.0f} s", flush=True)


def run_clusterings(paths: Paths, dataset: Dataset, size: int, clusterings: list[str], processes: int) -> None:
    if "Ideal" in clusterings:
        run_ideal(paths, dataset, size)
        clusterings = [c for c in clusterings if c != "Ideal"]
    tasks = []
    for c in clusterings:
        discard = dataset.discard if c == "Cb" else None
        for i in range(1, dataset.runs + 1):
            out = consensus_path(paths, dataset, size, c, i)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                tasks.append((sample_path(paths, dataset, size, i), out, CLUSTERINGS[c], dataset.length,
                              dataset.add_quality, discard))
    if not tasks:
        return
    start = time.time()
    errors = [r for r in cluster_files(tasks, processes) if r[3]]
    for out, _, _, error in errors:
        print(f"ERROR clustering {out}: {error}", flush=True)
        Path(out).unlink(missing_ok=True)
    print(f"{dataset.name} {size}: {len(tasks)} clusterings ({' '.join(clusterings)}) in "
          f"{time.time() - start:.0f} s", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} clusterings failed")


def run_algorithm(paths: Paths, dataset: Dataset, size: int, algorithm: str, processes: int) -> int:
    """Decodes the runs (if not done yet) and returns the number of successes."""
    out = folder(paths, dataset, size) / "results" / f"{algorithm}.csv"
    if not out.exists():
        clustering, decoder, threshold = ALGORITHMS[algorithm]
        settings = DecoderSettings(CODES[dataset.code], decoder, threshold, paths.source(dataset))
        runs = list(range(1, dataset.runs + 1))
        start = time.time()
        results = decode_files([consensus_path(paths, dataset, size, clustering, i) for i in runs], settings,
                               processes)
        failed = [r for r in results if r.error]
        for r in failed:
            print(f"ERROR decoding {r.path} with {algorithm}: {r.error}", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} decodings failed")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["run", "result", "strands", "strands_read", "inferred", "queue_size", "queue_fed", "seconds"])
            for i, r in zip(runs, results):
                d = r.result
                w.writerow([i, r.code, r.strands, d.strands_read, d.inferred, d.queue_size, d.queue_fed,
                            f"{r.seconds:.1f}"])
        tmp.replace(out)
        print(f"{dataset.name} {size} {algorithm}: {sum(r.code == 1 for r in results)} of {len(runs)} "
              f"({time.time() - start:.0f} s)", flush=True)
    with open(out, newline="") as f:
        return sum(row["result"] == "1" for row in csv.DictReader(f))


def run_queues(paths: Paths, dataset: Dataset, size: int, processes: int) -> dict[str, int]:
    from queues import QUEUE_FIELDS, classify_files
    out = folder(paths, dataset, size) / "results" / "queues.csv"
    if not out.exists():
        runs = list(range(1, dataset.runs + 1))
        counts = classify_files([consensus_path(paths, dataset, size, "Cm", i) for i in runs], dataset.code,
                                paths.source(dataset), processes)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["run", *QUEUE_FIELDS])
            for i, c in zip(runs, counts):
                w.writerow([i, *(c[k] for k in QUEUE_FIELDS)])
        tmp.replace(out)
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: sum(int(r[k]) for r in rows) for k in QUEUE_COLUMNS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="data sets (all, gimpel_H, gimpel_L or a name)")
    ap.add_argument("--sizes", type=int, nargs="+", help="sample sizes (default: all those of the paper)")
    ap.add_argument("--algorithms", nargs="+", default=["paper"], help="algorithms (default: paper)")
    ap.add_argument("--queues", action="store_true", help="also compute the statistics of Table S4")
    ap.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--results", type=Path, default=RESULTS, help="results CSV (default: %(default)s)")
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    ap.add_argument("--clean", action="store_true",
                    help="delete the samples and consensus files of each sample size when it is finished")
    args = ap.parse_args()
    paths = load_paths(args.config)
    algorithms = expand_algorithms(args.algorithms)
    for dataset in expand_datasets(args.datasets):
        sizes = args.sizes or list(dataset.sizes)
        if dataset.stored_samples and set(sizes) - set(dataset.sizes):
            raise SystemExit(f"{dataset.name}: there are no stored samples of size {sorted(set(sizes) - set(dataset.sizes))}")
        for size in sizes:
            clusterings = sorted({ALGORITHMS[a][0] for a in algorithms} | ({"Cm"} if args.queues else set()),
                                 key=STAGES.index)
            pending = [a for a in algorithms
                       if not (folder(paths, dataset, size) / "results" / f"{a}.csv").exists()]
            if args.queues and not (folder(paths, dataset, size) / "results" / "queues.csv").exists():
                pending.append("queues")
            if pending:
                needed = sorted({ALGORITHMS[a][0] for a in pending if a != "queues"} |
                                ({"Cm"} if "queues" in pending else set()), key=STAGES.index)
                missing = [c for c in needed if not all(consensus_path(paths, dataset, size, c, i).exists()
                                                        for i in range(1, dataset.runs + 1))]
                if missing:
                    make_samples(paths, dataset, [size])
                    run_clusterings(paths, dataset, size, missing, args.processes)
            cells = {"runs": dataset.runs}
            for a in algorithms:
                cells[a] = run_algorithm(paths, dataset, size, a, args.processes)
            if args.queues:
                cells.update(run_queues(paths, dataset, size, args.processes))
            update_results({(dataset.name, size): cells}, args.results)
            if args.clean:
                for sub in ["reads", *clusterings]:
                    shutil.rmtree(folder(paths, dataset, size) / sub, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
