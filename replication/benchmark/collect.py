"""Writes the results of the benchmark to the results CSV.

Usage (environment of the benchmark): python benchmark/collect.py [--results results/results.csv]
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import BENCHMARK_SIZE, DATASETS, RESULTS, load_paths, update_results  # noqa: E402

AUTHORS = {"BasicSet": "BasicSetDNAFountain", "Starcode": "StarcodeDNAFountain"}


def success(value) -> bool:
    return bool(value is True or value == 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=pathlib.Path, default=RESULTS)
    ap.add_argument("--config", type=pathlib.Path, help="paths file (default: paths.toml)")
    args = ap.parse_args()
    paths = load_paths(args.config)
    import dt4dds_benchmark
    import pandas as pd

    def read(files):
        frames = []
        for f in files:
            d = dt4dds_benchmark.pipelines.HDF5Manager(f).get_data()
            frames.append(d.overview.merge(d.results, on="id", how="left"))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    by_folder = {d.gimpel_folder: d.name for d in DATASETS.values() if d.code == "gimpel"}
    counts, runs = {}, {}

    def add(dataset, column, ok):
        counts.setdefault(dataset, {}).setdefault(column, 0)
        counts[dataset][column] += ok
        runs.setdefault(dataset, {}).setdefault(column, 0)
        runs[dataset][column] += 1

    decoding_data = paths.dt4dds_notebooks / "07_PoolExperiments" / "decoding_data"
    for scenario in ("bestcase", "worstcase"):
        m = read([decoding_data / scenario / "fountain_medium.hdf5"])
        for _, r in m.iterrows():
            column = AUTHORS.get(r["clustering.type"])
            dataset = by_folder.get(f"{scenario}/{r['metadata.coverage']}")
            if column and dataset:
                add(dataset, column, success(r["decoding_success"]))
    ours = sorted((paths.work / "benchmark" / "results").glob("pyrsdeco_*.hdf5"))
    if ours:
        m = read(ours)
        for _, r in m.iterrows():
            add(r["metadata.dataset"], r["metadata.combination"], success(r["decoding_success"]))
    for dataset, columns in runs.items():
        odd = {c: n for c, n in columns.items() if n != 10}
        if odd:
            print(f"WARNING: {dataset}: runs other than 10: {odd}")
    update_results({(d, BENCHMARK_SIZE): {"runs": 10, **c} for d, c in counts.items()}, args.results)
    for d in sorted(counts):
        print(d, counts[d])


if __name__ == "__main__":
    main()
