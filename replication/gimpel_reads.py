"""Reads of the fountain_medium design of the Gimpel et al. pool, with their quality scores.

In 07_PoolExperiments of dt4dds-benchmark_notebooks, demultiplex.py writes for
each mapped read only its sequence (the SEQ field of the SAM file of bbmap, in
the orientation of the design: the reverse complement if the read mapped to the
reverse strand) and drops its quality scores. The demultiplexed files are
versioned in that repository (demultiplexed/fountain_medium.txt and the ten
subsamples of the authors, fountain_medium.txt.downsampled.{j}).

For each line of fountain_medium.txt, samples/{dataset}/read_ids.txt.gz has the
name of the read of merged.fq.gz (the filtered and merged reads, see
download.py) used in the paper: a read with the sequence of the line, as is or
reverse complemented (then with its quality scores reversed). The reads are
identified by name because the order of the reads in merged.fq.gz changes from
one run of the filtering to another.
"""
from __future__ import annotations

import gzip
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")
DESIGN = "fountain_medium"
SUBSAMPLES = 10


def reverse_complement(s: bytes) -> bytes:
    return s.translate(COMPLEMENT)[::-1]


def read_fastq_gz(path):
    with gzip.open(path, "rb") as f:
        while True:
            header = f.readline()
            if not header:
                return
            s, plus, q = f.readline().strip(), f.readline(), f.readline().strip()
            if not header.startswith(b"@") or not plus.startswith(b"+") or len(s) != len(q):
                raise ValueError(f"{path}: malformed FASTQ record: {header!r}")
            yield header[1:].split()[0], s, q


def lines_of(text: bytes) -> list[bytes]:
    return [x.strip() for x in text.splitlines() if x.strip()]


def from_git(demultiplexed: Path, name: str, ref: str = "HEAD") -> bytes:
    """The file demultiplexed/name at revision ref of the repository that contains it."""
    r = subprocess.run(["git", "-C", str(demultiplexed.parent), "show", f"{ref}:./{demultiplexed.name}/{name}"],
                       capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{demultiplexed}: could not read {name} from git ({ref}): {r.stderr.decode().strip()}")
    return r.stdout


def all_reads(folder: Path, read_ids: Path) -> list[tuple[bytes, bytes, bytes, bool]]:
    """(name, sequence in the design orientation, quality, reverse) of every read of the design, in the order
    of fountain_medium.txt, with the reads of merged.fq.gz named in read_ids."""
    sequences = lines_of(from_git(folder / "demultiplexed", f"{DESIGN}.txt"))
    with gzip.open(read_ids, "rb") as f:
        names = lines_of(f.read())
    if len(names) != len(sequences):
        sys.exit(f"{read_ids}: {len(names)} read names for {len(sequences)} lines of {DESIGN}.txt")
    wanted = set(names)
    found = {name: (s, q) for name, s, q in read_fastq_gz(folder / "merged.fq.gz") if name in wanted}
    if len(found) != len(wanted):
        sys.exit(f"{folder / 'merged.fq.gz'}: {len(wanted) - len(found)} of the reads of {read_ids} are missing "
                 "(was merged.fq.gz produced by download.py?)")
    out = []
    for name, line in zip(names, sequences):
        s, q = found[name]
        if s == line:
            out.append((name, line, q, False))
        elif reverse_complement(s) == line:
            out.append((name, line, q[::-1], True))
        else:
            sys.exit(f"{folder / 'merged.fq.gz'}: read {name.decode()} does not have the sequence of its line of "
                     f"{DESIGN}.txt")
    return out


def authors_subsamples(folder: Path, read_ids: Path, seed: int = 0) -> list[list[tuple[bytes, bytes, bytes, bool]]]:
    """The ten subsamples of the authors (fountain_medium.txt.downsampled.{j}, all lengths, in their order),
    with quality scores. Since the .txt files only have the sequence, when a sequence appears several times
    the read (and its quality) is drawn among the reads of the lines of fountain_medium.txt with that sequence
    (see all_reads), without repeating reads within a subsample, with Python's random seeded with
    "{seed}/{scenario}/Cov{r}/fountain_medium/{j}"."""
    demultiplexed = folder / "demultiplexed"
    reads = defaultdict(list)
    for name, s, q, reverse in all_reads(folder, read_ids):
        reads[s].append((name, q, reverse))
    out = []
    for j in range(SUBSAMPLES):
        lines = lines_of(from_git(demultiplexed, f"{DESIGN}.txt.downsampled.{j}"))
        rng = random.Random(f"{seed}/{folder.parent.name}/{folder.name}/{DESIGN}/{j}")
        order, used, sample = {}, Counter(), []
        for s in lines:
            if s not in order:
                order[s] = list(range(len(reads[s])))
                rng.shuffle(order[s])
            name, q, reverse = reads[s][order[s][used[s]]]
            used[s] += 1
            sample.append((name, s, q, reverse))
        out.append(sample)
    return out
