"""Public benchmark: pyrsdeco inside 07_PoolExperiments of dt4dds-benchmark, fountain_medium.

Inputs: the ten subsamples of the authors of each folder, with the FASTQ next to them (prepare.py):
{work}/benchmark/data/{scenario}/Cov{r}/fountain_medium.downsampled.{j}.txt and .fq. Codec: RSDecoFountain
with the parameters of DNAFountain.medium_coderate_pool of the benchmark (24 payload bytes, 2 RS bytes,
K = 726, file pool/17kB.tar.gz) and read_length 129 (120 nt of the oligo, 6 of padding and 3 of index;
strands of other lengths are discarded). Success is decided by the Decoding pipeline of the benchmark,
which compares the decoded file with the original one.

Combinations:
  CmDNAFountain, CqDNAFountain   our clustering (length 129, add_quality 1) + the DNA Fountain decoder of
                                 the benchmark
  BasicSetDQ0, StarcodeDQ0       the clusterings used by the authors for fountain_medium (BasicSet, the
                                 naive clustering of Erlich et al.; Starcode sphereD6) + DQ0
  CmDQ0, CqDQ0                   our clustering + DQ0
(BasicSetDNAFountain and StarcodeDNAFountain are the results of the authors, read by collect.py.)
The runs use temporary folders (TMPDIR) that are deleted; the results go to the HDF5 files.

Usage (environment of the benchmark):
    python benchmark/run_benchmark.py [--part k --parts n] [--combinations ...] [--config paths.toml]
With --parts n, this process runs the runs k, k + n, k + 2n, ... and writes
{work}/benchmark/results/pyrsdeco_{k}.hdf5, so n processes can run in parallel.
"""
import argparse
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import DATASETS, load_paths  # noqa: E402

READ_LENGTH = 129


def combinations(dt4dds_benchmark, PyRSDeco):
    ours = {k: PyRSDeco(k, consensus=k, length=READ_LENGTH, add_quality=1) for k in ("majority", "quality")}
    dq0 = dict(decoder="dq", threshold=0)
    return {
        "CmDNAFountain": (ours["majority"], None),
        "CqDNAFountain": (ours["quality"], None),
        "BasicSetDQ0": (dt4dds_benchmark.clustering.BasicSet.default(), dq0),
        "StarcodeDQ0": (dt4dds_benchmark.clustering.Starcode("sphereD6", spheres=True, distance=6), dq0),
        "CmDQ0": (ours["majority"], dq0),
        "CqDQ0": (ours["quality"], dq0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--combinations", nargs="+", help="default: all")
    ap.add_argument("--subsamples", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--timeout", type=int, default=60 * 60)
    ap.add_argument("--config", type=pathlib.Path, help="paths file (default: paths.toml)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    os.environ["PYRSDECO_PYTHON"] = str(paths.pyrsdeco_python)
    import dt4dds_benchmark
    from pyrsdeco_dt4dds import DecodingWithFastq, PyRSDeco, RSDecoFountain
    dt4dds_benchmark.tools.logs.setup_console()

    data = paths.work / "benchmark" / "data"
    out = paths.work / "benchmark" / "results"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)  # the DNA Fountain decoder writes seen_barocdes.json in the current folder
    original = paths.dt4dds_benchmark / "input_files" / "pool" / "17kB.tar.gz"
    codec_data = paths.dt4dds_notebooks / "07_PoolExperiments" / "codec_data" / "fountain_medium"
    every = combinations(dt4dds_benchmark, PyRSDeco)
    names = args.combinations or list(every)
    size = original.stat().st_size
    pipelines = []
    for d in DATASETS.values():
        if d.code != "gimpel":
            continue
        scenario, coverage = d.gimpel_folder.split("/")
        for j in args.subsamples:
            for name in names:
                clustering, options = every[name]
                if options is None:
                    codec = dt4dds_benchmark.codecs.DNAFountain.medium_coderate_pool(size)
                else:
                    codec = RSDecoFountain.medium_coderate_pool(size, read_length=READ_LENGTH, **options)
                pipelines.append(DecodingWithFastq(
                    read_file=data / scenario / coverage / f"fountain_medium.downsampled.{j}.txt",
                    clustering=clustering, codec=codec, codec_folder=codec_data, input_file=original,
                    process_timeout=args.timeout,
                    metadata={"scenario": scenario, "coverage": coverage, "iteration": j, "combination": name,
                              "dataset": d.name}))
    pipelines = pipelines[args.part::args.parts]
    print(f"part {args.part} of {args.parts}: {len(pipelines)} runs", flush=True)
    dt4dds_benchmark.pipelines.HDF5Manager(out / f"pyrsdeco_{args.part}.hdf5").run(pipelines)


if __name__ == "__main__":
    main()
