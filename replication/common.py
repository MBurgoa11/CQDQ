"""Data sets, input paths and the results CSV shared by all the replication scripts.

All the experiments write their results to a single CSV file (by default
results/results.csv), with one row per data set and sample size and one column
per algorithm (number of successful decoding runs), plus the queue statistics
of Table S4. results/paper.csv has the same layout with the results
reported in the paper.
"""
from __future__ import annotations

import csv
import io
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

RESULTS = HERE / "results" / "results.csv"
PAPER = HERE / "results" / "paper.csv"

JEONG_CONS_DISCARD = (3, 15, 19, 80)
JEONG_UNCONS_DISCARD = (3, 15, 16, 79)


@dataclass(frozen=True)
class Dataset:
    name: str
    code: str                     # code preset of pyrsdeco (jeong, iibce, gimpel)
    sizes: tuple[int, ...]        # sample sizes (reads)
    discard: tuple[int, int, int, int]  # K1..K4 of ClusterBase
    length: int = 152             # read length
    add_quality: int = 0          # added to every input quality before clustering
    gimpel_folder: str = ""       # {bestcase,worstcase}/Cov{r} in dt4dds-benchmark_notebooks
    runs: int = 50
    seed: str = ""                # samples drawn from the full FASTQ file with this seed (see samples.py)

    @property
    def stored_samples(self) -> bool:
        """The samples are stored as positions (samples/{name}/positions_{size}.csv.gz), only for the
        sample sizes of the paper."""
        return self.code != "gimpel" and not self.seed


def _gimpel(fidelity: str, folder: str, r: int, sizes) -> Dataset:
    # Gimpel et al.: Cb uses the ranges of the constrained Jeong data set
    return Dataset(f"gimpel_{fidelity}{r}", "gimpel", tuple(sizes), JEONG_CONS_DISCARD, 120, 1, f"{folder}/Cov{r}")


DATASETS: dict[str, Dataset] = {
    "jeong_cons": Dataset("jeong_cons", "jeong", tuple(range(64000, 86001, 2000)), JEONG_CONS_DISCARD),
    "jeong_uncons": Dataset("jeong_uncons", "jeong", tuple(range(66000, 86001, 2000)), JEONG_UNCONS_DISCARD),
    **{f"gimpel_H{r}": _gimpel("H", "bestcase", r, range(250, 4001, 250)) for r in (2, 5, 10, 25, 1000)},
    **{f"gimpel_L{r}": _gimpel("L", "worstcase", r, range(5000, 50001, 5000)) for r in (5, 10, 25, 50, 1000)},
    # IIBCE: the clustering of Jeong et al. uses the ranges of the unconstrained data set
    "iibce": Dataset("iibce", "iibce", tuple(range(7500, 9501, 250)), JEONG_UNCONS_DISCARD),
    # Table S5: 200 samples per size drawn from the full IIBCE FASTQ file
    "iibce_full": Dataset("iibce_full", "iibce", tuple(range(4000, 9501, 500)), JEONG_UNCONS_DISCARD, runs=200,
                          seed="0/clemente"),
}
SUPPLEMENTARY_DATASETS = ["iibce_full"]  # not in the group "all"

# algorithm -> (clustering, decoder, threshold); Ideal maps the reads to the encoding oligos instead of
# clustering them (ideal.py)
ALGORITHMS: dict[str, tuple[str, str, int]] = {
    "CbDb": ("Cb", "db", 0), "Cb-Db": ("Cb-", "db", 0), "CmDb": ("Cm", "db", 0), "CmDQ0": ("Cm", "dq", 0),
    **{f"CqDQ{t}": ("Cq", "dq", t) for t in range(41)},
    "Ideal": ("Ideal", "dq", 0),
}
PAPER_ALGORITHMS = ["CbDb", "Cb-Db", "CmDb", "CmDQ0", "CqDQ0", "CqDQ20"]
BENCHMARK_COLUMNS = ["BasicSetDNAFountain", "StarcodeDNAFountain", "CmDNAFountain", "CqDNAFountain",
                     "BasicSetDQ0", "StarcodeDQ0"]
QUEUE_COLUMNS = ["queue1_reads", "queue1_incorrect", "queue2_reads", "queue2_incorrect"]
COLUMNS = ["dataset", "sample_size", "runs", *ALGORITHMS, *BENCHMARK_COLUMNS, *QUEUE_COLUMNS]
BENCHMARK_SIZE = "30x"  # the ten subsamples of Gimpel et al. at sequencing depth 30x


def expand_algorithms(names: list[str]) -> list[str]:
    """Algorithm names, with "paper" (PAPER_ALGORITHMS) and ranges such as CqDQ0-40."""
    out = []
    for name in names:
        if name == "paper":
            out += PAPER_ALGORITHMS
        elif name.startswith("CqDQ") and "-" in name[4:]:
            a, b = (int(x) for x in name[4:].split("-"))
            out += [f"CqDQ{t}" for t in range(a, b + 1)]
        elif name in ALGORITHMS:
            out.append(name)
        else:
            raise SystemExit(f"unknown algorithm: {name} (options: paper, {', '.join(ALGORITHMS)}, CqDQa-b)")
    return list(dict.fromkeys(out))


def expand_datasets(names: list[str]) -> list[Dataset]:
    """Data set names, with the families gimpel_H, gimpel_L and all (every data set but iibce_full)."""
    out = []
    for name in names:
        if name == "all":
            out += [d for k, d in DATASETS.items() if k not in SUPPLEMENTARY_DATASETS]
        elif name in ("gimpel_H", "gimpel_L"):
            out += [d for k, d in DATASETS.items() if k.startswith(name)]
        elif name in DATASETS:
            out.append(DATASETS[name])
        else:
            raise SystemExit(f"unknown data set: {name} (options: all, gimpel_H, gimpel_L, {', '.join(DATASETS)})")
    return list(dict.fromkeys(out))


def gimpel_read_ids(dataset: Dataset) -> Path:
    """Names of the reads of merged.fq.gz used for the lines of fountain_medium.txt (see gimpel_reads.py)."""
    return HERE / "samples" / dataset.name / "read_ids.txt.gz"


# ------------------------------------------------------------------ input paths

@dataclass(frozen=True)
class Paths:
    jeong_cons: Path              # FASTQ of the constrained data set of Jeong et al.
    jeong_uncons: Path            # FASTQ of the unconstrained data set of Jeong et al.
    iibce: Path                   # FASTQ of the IIBCE data set
    dt4dds_notebooks: Path        # clone of dt4dds-benchmark_notebooks (with the reads of download.py gimpel)
    dt4dds_benchmark: Path        # clone of dt4dds-benchmark
    work: Path                    # samples, consensus files and per-run results
    pyrsdeco_python: Path         # Python interpreter with pyrsdeco installed (used by the benchmark)

    def gimpel_folder(self, dataset: Dataset) -> Path:
        """Folder of the reads of a Gimpel et al. data set in dt4dds-benchmark_notebooks."""
        return self.dt4dds_notebooks / "07_PoolExperiments" / "exp_data" / dataset.gimpel_folder

    def source(self, dataset: Dataset) -> Path:
        """The original file encoded in the data set."""
        if dataset.code == "gimpel":
            return self.dt4dds_benchmark / "input_files" / "pool" / "17kB.tar.gz"
        return REPO / "data" / f"{dataset.code}_image.jpg"

    def oligos(self, dataset: Dataset) -> Path:
        """The encoding oligos of the data set, one per line (used by the Ideal decoder)."""
        return REPO / "data" / f"{dataset.code}_oligos.txt"


_PATH_LINE = re.compile(r'\s*(\w+)\s*=\s*"([^"]*)"\s*(#.*)?')


def load_paths(config: Path | None = None) -> Paths:
    """Reads paths.toml, made of lines `key = "path"` and # comments (a small subset of TOML, so that
    it can be read without tomllib). Relative paths are relative to the file; a pyrsdeco_python
    without "/" is a command searched in PATH."""
    config = Path(config or HERE / "paths.toml")
    values = {}
    for n, line in enumerate(config.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _PATH_LINE.fullmatch(line)
        if not m:
            raise SystemExit(f'{config}:{n}: expected key = "path"')
        values[m[1]] = m[2]
    fields = set(Paths.__dataclass_fields__)
    if set(values) != fields:
        raise SystemExit(f"{config}: unknown keys {sorted(set(values) - fields)}, "
                         f"missing keys {sorted(fields - set(values))}")

    def path(key, value):
        if key == "pyrsdeco_python" and "/" not in value:
            return Path(value)
        return (config.parent / Path(value).expanduser()).absolute()
    return Paths(**{k: path(k, v) for k, v in values.items()})


# ------------------------------------------------------------------ results CSV

def read_results(path: Path = RESULTS) -> dict[tuple[str, str], dict[str, str]]:
    """{(dataset, sample_size): row}"""
    if not Path(path).exists():
        return {}
    with open(path, newline="") as f:
        return {(r["dataset"], r["sample_size"]): r for r in csv.DictReader(f)}


def _sort_key(key: tuple[str, str]):
    names = list(DATASETS)
    dataset, size = key
    return (names.index(dataset) if dataset in names else len(names), dataset,
            size != BENCHMARK_SIZE, int(size) if size.isdigit() else 0)


def update_results(values: dict[tuple[str, str], dict[str, object]], path: Path = RESULTS) -> None:
    """Writes the given cells (dataset, sample_size) -> {column: value}, keeping the other ones."""
    rows = read_results(path)
    for (dataset, size), cells in values.items():
        row = rows.setdefault((dataset, str(size)), {"dataset": dataset, "sample_size": str(size)})
        for column, value in cells.items():
            if column not in COLUMNS:
                raise ValueError(f"unknown column: {column}")
            row[column] = str(value)
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    w.writeheader()
    for key in sorted(rows, key=_sort_key):
        w.writerow({c: rows[key].get(c, "") for c in COLUMNS})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(buffer.getvalue())
    tmp.replace(path)
