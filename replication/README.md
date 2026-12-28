# Reproducing the results of the paper

This folder contains everything needed to reproduce the results behind the tables and figures
of the paper and of its supplementary material: the random samples used in every run and the
scripts that run the experiments.

Every experiment writes to a single CSV file, `results/results.csv`, with one row per data set
and sample size and one column per algorithm (see [Results CSV](#7-results-csv)).
`results/paper.csv` has the same layout and holds the results reported in the paper, so a
replication can be checked cell by cell. The error profile of the IIBCE data set and the
classification of the strands of Table S6 are written to their own files,
`results/table_S{1,2,3,6}.csv` (see [Error profile and strands](#5-error-profile-and-strands)).

| Paper | Data sets | Command (section) |
|---|---|---|
| Table 1 | jeong_cons, jeong_uncons | `run.py` ([4](#4-experiments)) |
| Table 2 | gimpel_L* | `run.py` ([4](#4-experiments)) |
| Table 3 | iibce | `run.py` ([4](#4-experiments)) |
| Table 4 (public benchmark) | Gimpel et al., 30× subsamples | `benchmark/` ([6](#6-public-benchmark)) |
| Tables S1–S3 (error profile) | full IIBCE FASTQ file | `error_profile.py` ([5](#5-error-profile-and-strands)) |
| Table S4 (totals) | gimpel_H*, gimpel_L* | `run.py` ([4](#4-experiments)) |
| Table S5 (full IIBCE data set) | iibce_full | `run.py --algorithms Cb-Db CmDQ0 CqDQ20 Ideal` ([4](#4-experiments)) |
| Table S6 (strands of CqDQ20 and CqDQ0) | iibce_full | `strands.py` ([5](#5-error-profile-and-strands)) |
| Table S7 (ablation) | jeong_cons, jeong_uncons, gimpel_L25, iibce | `run.py` ([4](#4-experiments)) |
| Table S8 (queues) | jeong_cons, jeong_uncons, gimpel_H*, gimpel_L*, iibce | `run.py --queues` ([4](#4-experiments)) |
| Figure S2 (threshold) | jeong_cons (68,000), jeong_uncons (72,000) | `run.py --algorithms CqDQ0-40` ([4](#4-experiments)) |

Table S4 adds up, for each data set, the successful runs of all its sample sizes. Two statements
of the text are also reproduced: the share of reads with indels in the reduced IIBCE data set
(discussion of Table 3) is in the row `pool` of `results/table_S1.csv`, and CmDQ0 and CqDQ0 succeed
in exactly the same runs of iibce_full (Section S6) when their per-run results
(`{work}/iibce_full/{size}/results/{CmDQ0,CqDQ0}.csv`) are compared.

## Contents

| Path | |
|---|---|
| `paths.toml` | locations of the input data and of the work folder |
| `download.py` | downloads the reads of IIBCE and of Gimpel et al. and prepares them as in the paper |
| `common.py` | data sets, algorithms and the results CSV |
| `samples.py` | writes the samples of reads of every run |
| `gimpel_reads.py` | rebuilds the reads of the Gimpel et al. pool with their quality scores |
| `run.py` | runs clustering and decoding on the samples and writes the results CSV |
| `ideal.py` | the Ideal decoder of Table S5 (reads mapped to the encoding oligos) |
| `queues.py` | statistics of Table S8 |
| `align.py` | alignment of reads and consensus strands against the encoding oligos (Sections S4 and S6) |
| `error_profile.py` | Tables S1–S3: error profile of the IIBCE data set |
| `strands.py` | Table S6: strands of Cq decoded by D_Q20 and D_Q0 on iibce_full |
| `samples/` | positions of the reads of every sample of jeong_cons, jeong_uncons and iibce; names of the reads of the Gimpel et al. data sets |
| `benchmark/` | public benchmark of Gimpel et al. (dt4dds-benchmark) |
| `results/paper.csv` | results reported in the paper |

## 1. Data

The default locations below are those of `paths.toml`. Relative paths there are relative to
this folder, so every location can point anywhere.

### Jeong et al. (jeong_cons, jeong_uncons)

The merged (assembled) paired-end Illumina reads of the constrained and unconstrained data
sets of Jeong et al. (2021):

| Key in `paths.toml` | Default | Size | SHA-256 |
|---|---|---|---|
| `jeong_cons` | `raw/constrained.assembled.fastq` | 4.8 GB | `3a779b0bd73d908a8d08265f724a862367326b58db967845bbfc7d034fd6c272` |
| `jeong_uncons` | `raw/unconstrained.assembled.fastq` | 7.0 GB | `a753d8da165ecf72745f1a671234cafb01429c24037b411c63e5638409d5f70f` |

Download: the forward and reverse reads of both pools are in the folder `fastq_files` of the
repository of Jeong et al., https://github.com/jhjeong0702/dna-storage, as multi-part zip
archives. The files used in the paper are the reads of each pool merged with PEAR (Zhang et al.,
2014), whose output for `pear -f R1.fastq -r R2.fastq -o constrained` is
`constrained.assembled.fastq`. The SHA-256 digests above identify the files used in the paper
(`samples.py` warns if they differ).

### IIBCE (iibce, iibce_full)

The Ion Torrent reads of the IIBCE data set, without the reads that match barcodes of other
libraries: 1,246,607 reads of 152 nt. The samples of both data sets are taken from this file.

| Key in `paths.toml` | Default | Size | SHA-256 |
|---|---|---|---|
| `iibce` | `raw/iibce.fastq` | 408 MB | `25c315ed547611c79afe82004ef539b7e6767d9930388d3e7e5a965f5128d5d0` |

Download:

```bash
python download.py iibce
```

The reads are the NCBI Sequence Read Archive run
[SRR42190475](https://www.ncbi.nlm.nih.gov/sra/SRR42190475) (BioProject PRJNA1574462).
`download.py` downloads its FASTQ file from ENA, which keeps the original quality
scores: the FASTQ files of the NCBI Run Browser have the simplified scores of SRA Lite, which
change the consensus by quality. It then writes the reads to `iibce` of `paths.toml` with only
their original names, as in the file used in the paper, and checks the SHA-256 above.

The 1,500 encoding oligos of this data set (152 nt each) are in
[`../data/iibce_oligos.txt`](../data/iibce_oligos.txt), one per line. They are used by the Ideal
decoder (Table S5) and by the alignments of Tables S1–S3 and S6.

### Gimpel et al. (gimpel_H*, gimpel_L* and the public benchmark)

The reads of the in vitro pool experiments of Gimpel et al. (`07_PoolExperiments`), with the
code of their benchmark:

```bash
python download.py gimpel
```

It needs git, Java (for BBMap), a C compiler, make and zlib (for NGmerge), and about 3 GB of disk.
It clones [dt4dds-benchmark_notebooks](https://github.com/fml-ethz/dt4dds-benchmark_notebooks)
(commit `c45b360`) and [dt4dds-benchmark](https://github.com/fml-ethz/dt4dds-benchmark) (commit
`0928fd7`) to `dt4dds_notebooks` and `dt4dds_benchmark` of `paths.toml`, and installs BBMap 39.01
and NGmerge (commit `edc9116`) in `dt4dds-benchmark_notebooks/00_Tools`. Then it downloads from ENA
the sequencing runs ERR15127735–ERR15127744 (project PRJEB90546), checking their MD5, and filters
and merges them as `07_PoolExperiments/setup.sh` does, into
`exp_data/{bestcase,worstcase}/Cov{r}/merged.fq.gz`. The other steps of `setup.sh` are not
needed: the demultiplexed reads (`demultiplexed/fountain_medium.txt` and the ten subsamples of
the authors) are read from the git history of the repository (`HEAD`).

The demultiplexing of Gimpel et al. keeps only the sequence of each read. `gimpel_reads.py`
recovers the quality scores: for each line of `fountain_medium.txt`, it takes the read of
`merged.fq.gz` named in `samples/{dataset}/read_ids.txt.gz`, which has the sequence of the line
(or its reverse complement; then the qualities are reversed). The reads are identified by name
because their order in `merged.fq.gz` changes every time the filtering is run.

The file encoded in this pool, `dt4dds-benchmark/input_files/pool/17kB.tar.gz`, is the source
file of the `gimpel` code.

## 2. Configuration

Edit `paths.toml` (only lines `key = "path"` and comments). Besides the data above, it sets
the work folder (`work`), which holds samples, consensus files and per-run results, and
`pyrsdeco_python`, the Python interpreter of the pyrsdeco environment, used only by the public
benchmark. Every script accepts `--config FILE` to use another file.

Install pyrsdeco as described in the [main README](../README.md) and run the scripts from this
folder with that environment active.

## 3. Samples

Each sample size of each data set has 50 runs (200 for iibce_full), and each run decodes its own
random sample of reads. `run.py` writes the samples it needs automatically (`samples.py` can also
write them beforehand) to `{work}/{dataset}/{size}/reads/run{i}.fastq`.

- **jeong_cons, jeong_uncons, iibce**: `samples/{dataset}/positions_{size}.csv.gz` stores, for
  each run, the positions (0-based) of the sampled records in the full FASTQ file, in the order
  of the sample. Every record is copied verbatim.
- **iibce_full**: the samples are generated again from their seeds: run `i` of size `n` draws `n`
  records without replacement from the full IIBCE FASTQ file, with Python's
  `random.Random("0/clemente/{n}/{i-1}")`, and copies them verbatim in the order of the draw.
- **gimpel_H{r}, gimpel_L{r}**: the samples are generated again from their seeds: run `i` of size
  `n` draws `n` reads without replacement from all the reads of the design (any length), with
  Python's `random.Random("0/{scenario}/Cov{r}/{n}/{i-1}")`. Reads of a length other than 129 nt
  are then discarded, and the others are trimmed to the 120 nt of the oligo. The reads of the
  design are those of `merged.fq.gz` named in `samples/{dataset}/read_ids.txt.gz` (see
  [Data](#gimpel-et-al-gimpel_h-gimpel_l-and-the-public-benchmark)).

`samples.py` checks the SHA-256 of the input files and warns if they differ.

## 4. Experiments

```bash
python run.py DATASET [DATASET ...] [--sizes N ...] [--algorithms paper | NAME ...]
              [--queues] [--processes P] [--clean] [--results results/results.csv]
```

For each data set and sample size, `run.py` writes the samples, runs the clustering stages
needed by the requested algorithms, decodes the runs with each algorithm and stores the
number of successful runs in the results CSV. Data sets: `jeong_cons`, `jeong_uncons`, `iibce`,
`iibce_full`, `gimpel_H2` … `gimpel_H1000`, `gimpel_L5` … `gimpel_L1000`, and the groups
`gimpel_H`, `gimpel_L` and `all` (every data set except `iibce_full`).

Algorithms (columns of the results CSV):

- `CbDb`
- `Cb-Db`
- `CmDb`
- `CmDQ0`
- `CqDQ0`
- `CqDQt`
- `Ideal`: each read whose nearest encoding oligo differs from it in fewer than 3 RS symbols (of
  4 bases) is replaced by that oligo, and the other reads are discarded; the oligos are decoded
  with D_Q0 in the order of the reads, without clustering (`ideal.py`). Only for iibce and
  iibce_full, whose oligos are in `data/`.

All the results of the paper and of its supplementary material:

```bash
python run.py all --algorithms paper --queues --clean
python run.py jeong_cons --sizes 68000 --algorithms CqDQ0-40 --clean
python run.py jeong_uncons --sizes 72000 --algorithms CqDQ0-40 --clean
python strands.py --clean
python run.py iibce_full --algorithms Cb-Db CmDQ0 CqDQ0 CqDQ20 Ideal --clean
python error_profile.py
```

`strands.py` (Table S6) runs the decodings CqDQ0 and CqDQ20 of iibce_full, which `run.py` then
reuses; CqDQ0 is only needed to compare it with CmDQ0 run by run.

The work is resumable: samples, consensus files and per-run results already in the work folder
are not computed again, so an interrupted command can simply be run again. Per-run results
are kept in `{work}/{dataset}/{size}/results/{algorithm}.csv` (result of each run: 1 success,
2 wrong data, 0 not all symbols inferred). With `--clean`, the samples and consensus files of
each sample size are deleted once its results are written.

## 5. Error profile and strands

```bash
python error_profile.py [--processes P]
python strands.py [--processes P] [--clean]
```

Both align sequences against the 1,500 encoding oligos of the IIBCE data set (`align.py`): by edit
distance with unit costs, against the 3 oligos that share most 14-mers with the sequence, with a
free 3' end (the IIBCE reads are cut to 152 nt, so an insertion pushes the last bases of the oligo
out of the read). A sequence at distance at most 30 from its nearest oligo is aligned.

`error_profile.py` aligns every read of the IIBCE FASTQ file (a few seconds) and writes:

| File | |
|---|---|
| `results/table_S1.csv` | reads, aligned, not aligned, exact and with errors (Table S1, row `full`), and the same for the 10,000 reads of the reduced data set of Table 3 (row `pool`), with the reads with indels |
| `results/table_S2.csv` | for each quality score: correct bases and all bases of the aligned reads with that score, empirical probability of a correct base and probability according to the Phred scale |
| `results/table_S3.csv` | substitutions, insertions and deletions, oligo bases covered by the alignments and the rate of each error type |

`strands.py` decodes, strand by strand, the Cq consensus strands of every run of iibce_full with
the RS decoder as D_Q0 and D_Q20 do, aligns them against the oligos and classifies the strands read
by the decoders. It writes `{work}/iibce_full/{size}/results/strands.csv` for each sample size and
`results/table_S6.csv`, with one row per sample size and strand type; the rows with sample size
`total` are Table S6. It runs the clustering and the decodings it needs, like `run.py`.

## 6. Public benchmark

Table 4 runs pyrsdeco inside the benchmark of Gimpel et al. (`07_PoolExperiments`,
design `fountain_medium`) on the ten subsamples at sequencing depth 30× of each data set, provided
by the authors. Success is decided by the benchmark, which compares the decoded file with the
original one.

The clustering stage called Naive in the paper (the naive clustering of Erlich et al.) is
`BasicSet` in dt4dds-benchmark, so its columns are `BasicSetDNAFountain` and `BasicSetDQ0`.

| Column | Source |
|---|---|
| `BasicSetDNAFountain` | results of the authors |
| `StarcodeDNAFountain` | results of the authors |
| `CmDNAFountain` | `run_benchmark.py` |
| `CqDNAFountain` | `run_benchmark.py` |
| `BasicSetDQ0` | `run_benchmark.py` |
| `StarcodeDQ0` | `run_benchmark.py` |
| `CmDQ0`, `CqDQ0` | `run_benchmark.py` |

The results of the authors are read from their files
(`07_PoolExperiments/decoding_data/{scenario}/fountain_medium.hdf5`).

This part runs in the environment of the benchmark (Python 3.10, with `dt4dds_benchmark`
installed from its clone, `dt4dds_benchmark` in `paths.toml`, as described in its README,
including the BasicSet and Starcode clusterings and the DNA Fountain codec: the `install.sh`
scripts under `dt4dds_benchmark/clustering/bin/` and `dt4dds_benchmark/codecs/bin/`; some of
their shell scripts need `chmod +x`). The clustering and decoding of pyrsdeco run as
subprocesses with the interpreter set as `pyrsdeco_python` in `paths.toml`, so the two
environments are not mixed.

```bash
python benchmark/prepare.py                         # subsamples of the authors + FASTQ
for k in 0 1 2 3 4; do                              # 5 processes
    python benchmark/run_benchmark.py --part $k --parts 5 &
done; wait
python benchmark/collect.py                         # writes the rows (gimpel_*, 30x)
```

`prepare.py` writes, next to each subsample of the authors (`fountain_medium.downsampled.{j}.txt`),
a FASTQ file with the same reads and their quality scores (`.fq`). The clusterings of pyrsdeco
use those quality scores; the other clusterings read the `.txt` file as usual. The decoder
keeps only the consensus strands of 129 nt (120 nt of the oligo, plus the padding and index of
the pool) and uses their first 120 nt.

Files in `benchmark/`: `pyrsdeco_dt4dds.py` (the clustering `PyRSDeco` and the codec
`RSDecoFountain` for the benchmark), `cluster_dt4dds.py` and `pyrsdeco_cli.py` (the subprocesses
they run), and the three scripts above.

## 7. Results CSV

Table 1 of the paper also shows the results reported by Jeong et al. (2024) for their decoders;
they are not part of the CSV.

| Column | |
|---|---|
| `dataset`, `sample_size` | data set and sample size (`30x` for the public benchmark) |
| `runs` | runs per cell (50; 200 for iibce_full; 10 in the public benchmark) |
| `CbDb` … `CqDQ40`, `Ideal` | successful runs of each algorithm |
| `BasicSetDNAFountain` … `StarcodeDQ0` | successful runs in the public benchmark |
| `queue1_reads`, `queue1_incorrect` | Cm consensus strands that the RS decoder corrects by changing one base (summed over the runs), and how many of them are incorrect: their payload is not the one the encoder produces for their seed |
| `queue2_reads`, `queue2_incorrect` | the same for the strands corrected by changing several bases |
