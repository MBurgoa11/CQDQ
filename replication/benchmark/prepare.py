"""The ten subsamples of the authors of 07_PoolExperiments (dt4dds-benchmark_notebooks), with the FASTQ file next to them.

For each folder {bestcase,worstcase}/Cov{r} and j = 0..9 writes in {work}/benchmark/data/{scenario}/Cov{r}/:
  fountain_medium.downsampled.{j}.txt  the subsample of the authors: all the reads, of any length,
                                       untrimmed (with padding and index), in their order;
  fountain_medium.downsampled.{j}.fq   the same reads in the same order, with their quality scores, taken
                                       from merged.fq.gz (see gimpel_reads.authors_subsamples).
Each file is read back and checked.

Usage: python benchmark/prepare.py [--config paths.toml]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATASETS, gimpel_read_ids, load_paths  # noqa: E402
from gimpel_reads import DESIGN, authors_subsamples, lines_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    for d in DATASETS.values():
        if d.code != "gimpel":
            continue
        target = paths.work / "benchmark" / "data" / d.gimpel_folder
        target.mkdir(parents=True, exist_ok=True)
        for j, sample in enumerate(authors_subsamples(paths.gimpel_folder(d), gimpel_read_ids(d))):
            txt = target / f"{DESIGN}.downsampled.{j}.txt"
            fq = txt.with_suffix(".fq")
            txt.write_bytes(b"".join(s + b"\n" for _, s, _, _ in sample))
            fq.write_bytes(b"".join(b"@%s%s\n%s\n+\n%s\n" % (ident, b" rc" if rev else b"", s, q)
                                    for ident, s, q, rev in sample))
            back = fq.read_bytes().splitlines()
            ids = [x.split()[0] for x in back[0::4]]
            if (lines_of(txt.read_bytes()) != [s for _, s, _, _ in sample] or back[1::4] != lines_of(txt.read_bytes())
                    or len(set(ids)) != len(ids) or any(len(a) != len(b) for a, b in zip(back[1::4], back[3::4]))):
                sys.exit(f"{fq}: check failed")
        print(f"{d.name} ({d.gimpel_folder}): 10 subsamples of {len(sample)} reads", flush=True)


if __name__ == "__main__":
    main()
