"""Clustering stage of pyrsdeco with the interface of the clusterings of dt4dds-benchmark: reads -> consensus.

Input: INPUT (one sequence per line, the reads.txt of the benchmark). If the FASTQ file with
the same reads is next to it ({name}.fq next to {name}.txt), its quality scores are used
(it must have the same sequences in the same order); otherwise every base gets the quality
--constant-quality. Only the reads of --length bases are kept (the clustering groups reads by
Hamming distance and needs a fixed length).

Output: OUTPUT (clusters.txt: the consensus strands, one per line, in the order of pyrsdeco)
and, next to it, the consensus FASTQ with the quality of each base ({name}.fq), the input of
the decoder of pyrsdeco.

Usage (environment of pyrsdeco):
    python cluster_dt4dds.py INPUT OUTPUT --length N [--consensus quality|majority|base]
                             [--add-quality 1] [--constant-quality I]
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pyrsdeco.clustering import cluster_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--consensus", choices=("quality", "majority", "base"), default="quality")
    ap.add_argument("--add-quality", type=int, default=1)
    ap.add_argument("--constant-quality", default="I")
    args = ap.parse_args()
    start = time.time()

    sequences = [x.strip() for x in args.input.read_bytes().splitlines() if x.strip()]
    fq = args.input.with_suffix(".fq")
    if fq.exists():
        lines = fq.read_bytes().splitlines()
        fq_sequences, qualities = [x.strip() for x in lines[1::4]], [x.strip() for x in lines[3::4]]
        if fq_sequences != sequences:
            sys.exit(f"{fq}: the FASTQ file does not have the same reads, in the same order, as {args.input}")
        origin = f"quality scores of {fq.name}"
    else:
        qualities = [args.constant_quality.encode() * len(s) for s in sequences]
        origin = f"constant quality {args.constant_quality!r} (there is no {fq.name})"

    records = [b"@%d\n%s\n+\n%s\n" % (i, s, q) for i, (s, q) in enumerate(zip(sequences, qualities))
               if len(s) == args.length]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        reads = Path(tmp) / "reads.fastq"
        reads.write_bytes(b"".join(records))
        consensus = Path(tmp) / "consensus.fastq"
        result = cluster_file(reads, consensus, args.consensus, args.length, args.add_quality)
        strands = consensus.read_bytes().splitlines()[1::4]
        args.output.write_bytes(b"".join(s + b"\n" for s in strands))
        shutil.copy(consensus, args.output.with_suffix(".fq"))
    print(f"{len(sequences)} reads ({origin}); {len(records)} of {args.length} nt "
          f"({100 * len(records) / max(len(sequences), 1):.1f} %), {len(sequences) - len(records)} discarded; "
          f"{result.summary()} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
