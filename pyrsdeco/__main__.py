"""Command line of pyrsdeco: clustering and decoding stages.

    python -m pyrsdeco cluster READS.fastq CONSENSUS.fastq [--clustering quality|majority|base]
                       [--discard K1 K2 K3 K4] [--length 152] [--add-quality N]
        Clustering stage: writes the consensus strands of READS.fastq, in the order in
        which the decoder reads them, with the quality of each base.
          --clustering quality               C_q, quality-weighted consensus
          --clustering majority              C_m, majority consensus
          --clustering base                  C_b-, the original clustering
          --clustering base --discard ...    C_b, with its discard of single reads
                                             (Jeong et al. used 3 15 19 80 on the constrained
                                             data set and 3 15 16 79 on the unconstrained one)

    python -m pyrsdeco decode CONSENSUS.fastq [...] [--decoder dq --threshold T | --decoder db]
                       [--code jeong|iibce|gimpel] [--source FILE] [--output FILE --file-size BYTES]
                       [--csv RESULTS.csv] [--processes P]
        Decoding stage: decodes each consensus file (or a text file with one sequence per
        line, without qualities) and prints the result.
          --decoder dq --threshold T         DQ_T: erasures from quality scores and
                                             two queues of corrected strands
          --decoder db                       D_b, the original decoding stage (with
                                             the base clustering)
        With --source (the original file), the decoded data are compared with it. With a single
        input, --output writes the decoded file, truncated to --file-size bytes (only if all
        source symbols were inferred; otherwise the exit code is 1).

Codes (--code): jeong (data sets of Jeong et al.: K = 16050, 152-nt strands), iibce (IIBCE
data set: K = 1072, 152 nt) and gimpel (data sets of Gimpel et al.: K = 726, delta = 0.1, 120-nt
strands). --rng, --K, --c, --delta, --payload-bytes and --rs-fcr override the parameters of the
preset.

Results: 1 success, 2 all symbols inferred but different from the source data, 0 not all
symbols inferred, -1 the file could not be read or decoded.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

from .codes import CODES
from .consensus import MAX_THRESHOLD, check_threshold
from .soliton import GENERATORS


def _threshold(text: str) -> int:
    try:
        return check_threshold(int(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer from 0 to {MAX_THRESHOLD}") from None


def _positive(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        v = 0
    if v < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return v


def cmd_cluster(args) -> int:
    from .clustering import cluster_file
    if args.discard is not None and args.clustering != "base":
        sys.exit("--discard can only be used with --clustering base")
    start = time.time()
    result = cluster_file(args.reads, args.consensus, args.clustering, args.length, args.add_quality,
                          None if args.discard is None else tuple(args.discard))
    print(f"{args.reads}: {result.summary()} -> {args.consensus} ({time.time() - start:.1f} s)")
    return 0


CSV_COLUMNS = ["file", "result", "strands", "strands_read", "inferred", "queue_size", "queue_fed", "queue2",
               "seconds", "error"]


def cmd_decode(args) -> int:
    from .batch import DecoderSettings, decode_files, decode_strands
    if args.output is not None and len(args.consensus) != 1:
        sys.exit("--output can only be used with a single input file")
    if args.source is not None and not args.source.exists():
        sys.exit(f"source file not found: {args.source}")
    code = CODES[args.code].replace(rng=args.rng, K=args.K, c=args.c, delta=args.delta,
                                    payload_bytes=args.payload_bytes, rs_fcr=args.rs_fcr)
    settings = DecoderSettings(code, args.decoder, args.threshold, args.source, args.read_length)

    if args.output is not None:
        decoder = settings.build()
        r, n = decode_strands(decoder, settings, args.consensus[0], return_values=True)
        print(f"{args.consensus[0]}: {n} strands, {r.strands_read} read; {r.message} "
              f"({r.inferred} of {code.K} symbols)")
        if r.inferred != code.K:
            return 1
        data = b"".join(v.to_bytes(code.payload_bytes, "big") for v in r.values)
        args.output.write_bytes(data[:args.file_size] if args.file_size else data)
        return 0 if r.result == 1 else 1

    def report(f) -> None:
        if f.error:
            print(f"{f.path}: ERROR {f.error}", flush=True)
        else:
            print(f"{f.path}: {f.code} ({f.result.message}; {f.strands} strands, {f.result.strands_read} read, "
                  f"{f.seconds:.1f} s)", flush=True)

    results = decode_files(args.consensus, settings, args.processes, report)
    if args.csv is not None:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLUMNS)
            for x in results:
                r = x.result
                w.writerow([x.path, x.code, x.strands] +
                           ([r.strands_read, r.inferred, r.queue_size, r.queue_fed, r.queue2] if r else [""] * 5) +
                           [f"{x.seconds:.2f}", x.error or ""])
    counts = {c: sum(x.code == c for x in results) for c in (1, 2, 0, -1)}
    print(f"{settings.name}: " + ", ".join(f"{v} with result {c}" for c, v in counts.items() if v))
    return 1 if counts[-1] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pyrsdeco", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("cluster", help="clustering stage: reads -> consensus strands")
    p.add_argument("reads", type=Path, help="FASTQ file of reads")
    p.add_argument("consensus", type=Path, help="consensus FASTQ file to write")
    p.add_argument("--clustering", choices=("quality", "majority", "base"), default="quality",
                   help="consensus of each cluster (default: %(default)s)")
    p.add_argument("--discard", type=int, nargs=4, metavar=("K1", "K2", "K3", "K4"),
                   help="only with --clustering base: discard each single-read cluster whose minimum Hamming "
                        "distance d to the reads of the clusters of 2 or more reads satisfies K1 <= d <= K2 or "
                        "K3 <= d <= K4")
    p.add_argument("--length", type=_positive, default=152,
                   help="length of every read; files with other lengths are rejected (default: %(default)s)")
    p.add_argument("--add-quality", type=int, default=0, metavar="N",
                   help="add N to every input quality score (default: %(default)s)")
    p.set_defaults(function=cmd_cluster)

    p = sub.add_parser("decode", help="decoding stage: consensus strands -> source data")
    p.add_argument("consensus", type=Path, nargs="+",
                   help="consensus FASTQ files (or text files with one sequence per line)")
    p.add_argument("--decoder", choices=("dq", "db"), default="dq",
                   help="dq: DecoderQ; db: DecoderBase (default: %(default)s)")
    p.add_argument("--threshold", type=_threshold, default=0,
                   help=f"erasure threshold t of DecoderQ, from 0 to {MAX_THRESHOLD} (default: %(default)s)")
    p.add_argument("--code", choices=tuple(CODES), default="jeong",
                   help="code parameters of the data set (default: %(default)s)")
    p.add_argument("--rng", choices=tuple(GENERATORS), help="random number generator of the data set")
    p.add_argument("--K", type=_positive, help="number of source symbols")
    p.add_argument("--c", type=float, help="parameter c of the robust soliton distribution")
    p.add_argument("--delta", type=float, help="parameter delta of the robust soliton distribution")
    p.add_argument("--payload-bytes", type=_positive, help="payload bytes of each strand")
    p.add_argument("--rs-fcr", type=int, choices=(0, 1),
                   help="first root of the RS generator: 1 (alpha, alpha^2; Jeong et al. and IIBCE) or 0 (1, alpha; "
                        "Gimpel et al.)")
    p.add_argument("--source", type=Path, help="original file, to check the decoded data")
    p.add_argument("--read-length", type=_positive,
                   help="keep only the strands of this length and use their first bases (default: the strand "
                        "length of the code)")
    p.add_argument("--output", type=Path, help="write the decoded file (single input only)")
    p.add_argument("--file-size", type=int, default=0, help="truncate --output to this many bytes")
    p.add_argument("--csv", type=Path, help="write one row per input file to this CSV file")
    p.add_argument("--processes", type=_positive, default=min(4, os.cpu_count() or 1),
                   help="parallel processes (default: %(default)s)")
    p.set_defaults(function=cmd_decode)

    args = ap.parse_args(argv)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
