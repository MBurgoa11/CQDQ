"""Downloads the input data and prepares it as in the paper.

    python download.py {gimpel,iibce} ... [--config paths.toml] [--force]

iibce: the reads of the IIBCE data set (iibce in paths.toml).
  1. Downloads from ENA the FASTQ file of the NCBI SRA run SRR42190475 (BioProject
     PRJNA1574462), by HTTPS or HTTP, next to the iibce file.
  2. Writes the reads to the iibce file with only their original names, as in the file
     used in the paper (ENA names each read "@SRR42190475.<n> <original name>/1"), and
     checks its SHA-256.

gimpel: the reads of Gimpel et al. (gimpel_H*, gimpel_L* and the public benchmark).
  1. Clones dt4dds-benchmark_notebooks and dt4dds-benchmark (dt4dds_notebooks and
     dt4dds_benchmark in paths.toml) at the commits used in the paper. An existing
     clone is left as it is, with a warning if it is at another commit.
  2. Installs in dt4dds-benchmark_notebooks/00_Tools the tools of
     07_PoolExperiments/setup.sh: BBMap 39.01 (as bbmap/install.sh does) and NGmerge,
     built from the commit used in the paper (ngmerge/install.sh takes the latest
     one). BBMap needs Java; NGmerge, a C compiler, make and zlib.
  3. Downloads from ENA (project PRJEB90546) the paired reads of the runs
     ERR15127735-ERR15127744 to 07_PoolExperiments/exp_data/{scenario}/Cov{r}/
     R1_original.fq.gz and R2_original.fq.gz (1.9 GB in total), by HTTPS or HTTP.
  4. Filters the reads with bbduk and merges the pairs with NGmerge, with the
     parameters of setup.sh, into exp_data/{scenario}/Cov{r}/merged.fq.gz. The order
     of the merged reads changes from one run to another (bbduk is multithreaded);
     the samples do not depend on it (see gimpel_reads.py).
  5. Checks that every read of samples/{dataset}/read_ids.txt.gz is in merged.fq.gz,
     with the sequence of its line of fountain_medium.txt.

The other steps of setup.sh (demultiplexing, subsampling and error analysis) are not
needed: the demultiplexed reads and the subsamples of the authors are read from the
git history of dt4dds-benchmark_notebooks. Every step is skipped if its output is
already there; --force repeats the filtering and merging (gimpel) or the conversion (iibce).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import DATASETS, Paths, gimpel_read_ids, load_paths

NOTEBOOKS = ("https://github.com/fml-ethz/dt4dds-benchmark_notebooks", "c45b36098bb3ded2d0c75d6b0e7468056841b7cb")
BENCHMARK = ("https://github.com/fml-ethz/dt4dds-benchmark", "0928fd7f26709ce63fd4d0765c50db1be8af0f7d")
NGMERGE = ("https://github.com/jsh58/NGmerge", "edc9116d0f1d855a16f7bb956409594c5488270f")
BBMAP = "https://sourceforge.net/projects/bbmap/files/BBMap_39.01.tar.gz/download"
ENA = ("https://ftp.sra.ebi.ac.uk/vol1/run", "http://ftp.sra.ebi.ac.uk/vol1/run")
ENA_REPORT = ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession={}&result=read_run"
              "&fields=fastq_ftp,fastq_md5,fastq_bytes&format=tsv")
IIBCE_RUN = "SRR42190475"  # NCBI SRA, BioProject PRJNA1574462

# folder -> ENA run, (size, MD5) of R1_original.fq.gz and of R2_original.fq.gz
GIMPEL_RUNS = {
    "bestcase/Cov2": ("ERR15127735", (83084130, "5a1700a130dd77a0158fbb449bf88a41"),
                      (85294046, "b6961409838eaf7981f8562d56da0a80")),
    "bestcase/Cov5": ("ERR15127736", (106884698, "2926d900a38d514959b56098ca367e09"),
                      (109767580, "71b2077c6a3ac042c5e3c66bafb03278")),
    "bestcase/Cov10": ("ERR15127737", (110423904, "20990d195f4c53d827c382e2f100f7c6"),
                       (113309424, "c62281a66aea4fbe1d95ef8a912f4b63")),
    "bestcase/Cov25": ("ERR15127738", (113263650, "fec6ccd2d1ea08b4e2db90a54295d6ab"),
                       (116441788, "3080901c9efe2e3a53a96662cdba59b1")),
    "bestcase/Cov1000": ("ERR15127739", (47128140, "64547759196c68f8bd6d340cbe132de6"),
                         (48962468, "604951bf2220955e5ee7f207ab03a2ae")),
    "worstcase/Cov5": ("ERR15127740", (76996535, "3b25cecc9b75e9f2399997a64914a59a"),
                       (80074328, "7657ab3a8162385eacce6828444d2a83")),
    "worstcase/Cov10": ("ERR15127741", (91531058, "5ec892e8e00329b367db39f89316e555"),
                        (95336561, "ed3263bd54c882a7deb27bbda9f0140d")),
    "worstcase/Cov25": ("ERR15127742", (83489828, "fd7a653f813737c945f63f8439cd74d1"),
                        (86822616, "2690f58902edd2ce950d4b9bc2f35561")),
    "worstcase/Cov50": ("ERR15127743", (79509626, "4d3216053e11b37147302e96e0732e9e"),
                        (82890005, "a5edb720be2425318cdcc460c76baf58")),
    "worstcase/Cov1000": ("ERR15127744", (80093237, "e838681fa048a5862ef7e664bd86d71a"),
                          (83211765, "0c19edd499b4214f36bc11e50eb975d9")),
}
# parameters of 07_PoolExperiments/setup.sh (bbduk) and 00_Tools/ngmerge/run.sh (NGmerge)
BBDUK_OPTIONS = ["ktrim=r", "k=23", "mink=11", "hdist=1", "tpe", "tbo", "maq=10", "minlen=100"]
NGMERGE_OPTIONS = ["-d", "-e", "20", "-z", "-v"]
ATTEMPTS = 10


def run(cmd: list, **kwargs) -> None:
    print("$ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def require(*programs: str) -> None:
    missing = [p for p in programs if shutil.which(p) is None]
    if missing:
        sys.exit(f"not found in PATH: {', '.join(missing)}")


def digest(path: Path, algorithm: str = "md5") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def md5_of(path: Path) -> str:
    return digest(path, "md5")


def fetch(urls: list[str], dest: Path, size: int | None = None, md5: str | None = None) -> None:
    """Downloads dest from urls (tried in turn), resuming an interrupted download (dest.part); if size and
    md5 are given, checks them. Gives up after ATTEMPTS consecutive attempts that receive nothing."""
    if size is not None and dest.exists() and dest.stat().st_size == size and md5_of(dest) == md5:
        print(f"{dest}: already downloaded", flush=True)
        return
    part = dest.with_name(dest.name + ".part")
    failures = mismatches = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            if have == size and md5_of(part) == md5:
                break
            mismatches += 1
            if mismatches == 3:
                sys.exit(f"{dest.name}: the downloaded file does not have the expected size and MD5")
            print(f"{part}: wrong size or MD5, downloading it again", flush=True)
            part.unlink()
            have = 0
        url = urls[failures % len(urls)]
        received, error = 0, None
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(request, timeout=60) as r:
                with open(part, "ab" if have and r.status == 206 else "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                        received += len(block)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            error = e
        if size is None and error is None:
            break
        if received:
            failures = 0  # some progress: resume from where it stopped
            continue
        failures += 1
        print(f"{url}: {error or 'nothing received'} (attempt {failures} of {ATTEMPTS})", flush=True)
        if failures == ATTEMPTS:
            sys.exit(f"{dest.name}: could not be downloaded from {' or '.join(urls)}")
        time.sleep(min(60, 5 * failures))
    part.replace(dest)
    print(f"{dest}: downloaded", flush=True)


def clone(url: str, commit: str, path: Path) -> None:
    if path.exists():
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        if head.stdout.strip() != commit:
            print(f"warning: {path} is not at commit {commit} (the one used in the paper)", flush=True)
        return
    run(["git", "clone", "--quiet", url, path])
    run(["git", "-C", path, "checkout", "--quiet", commit])


def install_tools(tools: Path) -> None:
    bbmap = tools / "bbmap" / "code"
    if not (bbmap / "bbduk.sh").exists():
        require("tar")
        shutil.rmtree(bbmap, ignore_errors=True)
        bbmap.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "BBMap_39.01.tar.gz"
            fetch([BBMAP], archive)
            run(["tar", "-zxf", archive, "--strip-components=1", "-C", bbmap])
    ngmerge = tools / "ngmerge" / "code"
    if not (ngmerge / "NGmerge").exists():
        require("make")
        shutil.rmtree(ngmerge, ignore_errors=True)
        clone(*NGMERGE, ngmerge)
        run(["make", "-C", ngmerge])
    else:
        clone(*NGMERGE, ngmerge)  # only checks the commit


def filter_and_merge(folder: Path, tools: Path, force: bool) -> None:
    merged = folder / "merged.fq.gz"
    if merged.exists() and not force:
        print(f"{merged}: already there", flush=True)
        return
    filtered = [folder / "R1.fq.gz", folder / "R2.fq.gz"]
    bbmap = tools / "bbmap" / "code"
    run([bbmap / "bbduk.sh", f"in1={folder / 'R1_original.fq.gz'}", f"in2={folder / 'R2_original.fq.gz'}",
         f"out1={filtered[0]}", f"out2={filtered[1]}", f"ref={bbmap / 'resources' / 'adapters.fa'}",
         *BBDUK_OPTIONS, "overwrite=t"])
    partial = folder / "merged.partial.fq.gz"
    run([tools / "ngmerge" / "code" / "NGmerge", "-1", filtered[0], "-2", filtered[1], "-o", partial,
         *NGMERGE_OPTIONS])
    partial.replace(merged)
    for f in filtered:
        f.unlink()


def gimpel(paths: Paths, force: bool) -> None:
    require("git", "java")
    clone(*NOTEBOOKS, paths.dt4dds_notebooks)
    clone(*BENCHMARK, paths.dt4dds_benchmark)
    tools = paths.dt4dds_notebooks / "00_Tools"
    install_tools(tools)
    datasets = [d for d in DATASETS.values() if d.code == "gimpel"]
    for d in datasets:
        run_id, *files = GIMPEL_RUNS[d.gimpel_folder]
        folder = paths.gimpel_folder(d)
        folder.mkdir(parents=True, exist_ok=True)
        scenario, coverage = d.gimpel_folder.split("/")
        for mate, (size, md5) in zip(("R1", "R2"), files):
            name = f"{scenario}_{coverage}_{mate}_original.fq.gz"
            fetch([f"{base}/{run_id[:6]}/{run_id}/{name}" for base in ENA], folder / f"{mate}_original.fq.gz", size,
                  md5)
        filter_and_merge(folder, tools, force)
    from gimpel_reads import all_reads
    for d in datasets:
        reads = all_reads(paths.gimpel_folder(d), gimpel_read_ids(d))
        print(f"{d.name} ({d.gimpel_folder}): the {len(reads)} reads of the samples are in merged.fq.gz", flush=True)


def ena_fastq(run_id: str) -> tuple[list[str], int, str]:
    """URLs (HTTPS and HTTP), size and MD5 of the FASTQ file that ENA serves for a single-end run."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(ENA_REPORT.format(run_id), timeout=60) as r:
                lines = r.read().decode().splitlines()
            break
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            print(f"ENA file report of {run_id}: {e} (attempt {attempt} of {ATTEMPTS})", flush=True)
            time.sleep(min(60, 5 * attempt))
    else:
        sys.exit(f"could not get the file report of {run_id} from ENA")
    rows = [line.split("\t") for line in lines if line.strip()]
    row = dict(zip(rows[0], rows[1])) if len(rows) > 1 else {}
    if not row.get("fastq_ftp"):
        sys.exit(f"ENA does not serve the reads of {run_id} yet (it copies them from the NCBI SRA some time after "
                 "their release); try again later")
    url, md5, size = (row[k].split(";")[0] for k in ("fastq_ftp", "fastq_md5", "fastq_bytes"))
    return [f"https://{url}", f"http://{url}"], int(size), md5


def restore_names(src: Path, dest: Path) -> int:
    """Writes the reads of the ENA FASTQ file src to dest with only their original names: ENA names each read
    "@{run}.{n} {original name}/1". Returns the number of reads."""
    part = dest.with_name(dest.name + ".part")
    n = 0
    with gzip.open(src, "rb") as f, open(part, "wb") as out:
        while header := f.readline():
            seq, plus, qual = f.readline().rstrip(b"\r\n"), f.readline(), f.readline().rstrip(b"\r\n")
            fields = header[1:].split()
            if not header.startswith(b"@") or not plus.startswith(b"+") or len(fields) < 2 or len(qual) != len(seq):
                sys.exit(f"{src}: read {n + 1} is not a FASTQ record named '@{IIBCE_RUN}.<n> <original name>'")
            name = fields[1].removesuffix(b"/1")
            out.write(b"@" + name + b"\n" + seq + b"\n+\n" + qual + b"\n")
            n += 1
    part.replace(dest)
    return n


def iibce(paths: Paths, force: bool) -> None:
    from samples import SHA256
    dest, expected = paths.iibce, SHA256["iibce"]
    if dest.exists() and not force and digest(dest, "sha256") == expected:
        print(f"{dest}: already there", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls, size, md5 = ena_fastq(IIBCE_RUN)
    archive = dest.with_name(f"{IIBCE_RUN}.fastq.gz")
    fetch(urls, archive, size, md5)
    n = restore_names(archive, dest)
    sha256 = digest(dest, "sha256")
    if sha256 != expected:
        sys.exit(f"{dest}: {n} reads, but its SHA-256 is {sha256}, not that of the file used in the paper "
                 f"({expected}): the samples would not be those of the paper")
    print(f"{dest}: {n} reads, the file used in the paper (SHA-256 {sha256})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=["gimpel", "iibce"], help="data sets to download")
    ap.add_argument("--config", type=Path, help="paths file (default: paths.toml)")
    ap.add_argument("--force", action="store_true",
                    help="repeat the filtering and merging (gimpel) or the conversion (iibce)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    if "iibce" in args.datasets:
        iibce(paths, args.force)
    if "gimpel" in args.datasets:
        gimpel(paths, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
