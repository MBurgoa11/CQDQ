# pyrsdeco

Clustering and decoding stages for DNA data storage with the DNA Fountain architecture
(Reed–Solomon inner code + LT outer code), with reliability assessment of the inner RS
correction and optional use of sequencing quality scores.

This repository accompanies the paper

> M. Burgoa, G. Dufort y Álvarez, G. Eastman, S. Licandro Errazola, P. Smircich,
> J. Sotelo-Silveira, Á. Martín. *Improved DNA data storage decoding through read quality
> assessment.*

It contains the decoder (`pyrsdeco/`) and the scripts and instructions needed to reproduce
every result reported in the paper (`replication/`, see [replication/README.md](replication/README.md)).

The code is archived in Zenodo: [doi:10.5281/zenodo.25751923](https://doi.org/10.5281/zenodo.25751923).

## Contents

| Path | |
|---|---|
| `pyrsdeco/` | Python package: clustering stages, RS inner decoder, LT outer decoder, and the pseudo-random generators of the three encoders used in the paper |
| `data/` | Source files encoded in the data sets of Jeong et al. (`jeong_image.jpg`) and IIBCE (`iibce_image.jpg`), and the encoding oligos of IIBCE (`iibce_oligos.txt`) |
| `replication/` | Sampling, experiment and benchmark scripts, plus the samples used in the paper |

## Installation

With conda:

```bash
conda env create -f environment.yml
conda activate pyrsdeco
```

or with pip, in any environment with Python ≥ 3.10:

```bash
pip install -e .
```

The only dependencies are `numpy` and `numba`. The package installs the command `rsdeco`
(equivalent to `python -m pyrsdeco`).

## Usage

Decoding a set of reads takes two steps: clustering (reads → consensus strands, sorted in
the order in which the decoder reads them) and decoding (consensus strands → source data).

```bash
# CqDQ20
rsdeco cluster reads.fastq consensus.fastq --clustering quality
rsdeco decode consensus.fastq --decoder dq --threshold 20 --code jeong --source data/jeong_image.jpg

# CmDQ0
rsdeco cluster reads.fastq consensus.fastq --clustering majority
rsdeco decode consensus.fastq --decoder dq --threshold 0 --code jeong --source data/jeong_image.jpg
```

`rsdeco decode` accepts several consensus files (decoded in parallel with `--processes`) and
can write one row per file with `--csv`. With a single input file, `--output FILE` writes the
decoded data (truncated to `--file-size` bytes). The consensus file may also be a text file
with one sequence per line; in that case no quality scores are available and `--threshold`
has no effect.

### Algorithms of the paper

| Paper | Command line |
|---|---|
| $C_b$ | `cluster --clustering base --discard K1 K2 K3 K4` |
| $C_{b-}$ | `cluster --clustering base` |
| $C_m$ | `cluster --clustering majority` |
| $C_q$ | `cluster --clustering quality` |
| $D_b$ | `decode --decoder db` |
| $D_{Q_t}$ | `decode --decoder dq --threshold t` |

The discard ranges `K1 K2 K3 K4` of ClusterBase are those of Jeong et al.: `3 15 19 80` for
their constrained data set and `3 15 16 79` for the unconstrained one. Single-read clusters
whose minimum Hamming distance `d` to the reads of larger clusters satisfies `K1 ≤ d ≤ K2` or
`K3 ≤ d ≤ K4` are discarded.

Other options of `cluster`: `--length` (read length, 152 by default; reads must all have that
length) and `--add-quality N` (added to every quality score; the paper uses 1 for the data of
Gimpel et al., whose merged reads may have quality 0).

### Codes

The decoder must regenerate the seeds and symbol selections of the encoder exactly, so each
data set has a code preset (`--code`):

| Preset | Data sets | K | c | δ | Payload | Strand |
|---|---|---|---|---|---|---|
| `jeong` | Jeong et al. (constrained and unconstrained) | 16,050 | 0.025 | 0.001 | 32 bytes | 152 nt |
| `iibce` | IIBCE | 1,072 | 0.025 | 0.001 | 32 bytes | 152 nt |
| `gimpel` | Gimpel et al. | 726 | 0.025 | 0.1 | 24 bytes | 120 nt |

Every strand is a 4-byte seed, the payload, and 2 RS bytes. The pseudo-random generator and
the degree distribution of the encoder of each data set are reproduced bit-exactly in
`pyrsdeco/rng_jeong.py`, `rng_iibce.py`, `rng_gimpel.py` and `soliton.py`. `--rng`, `--K`,
`--c`, `--delta`, `--payload-bytes` and `--rs-fcr` override the parameters of a preset.

With `--source`, the decoded data are compared with the original file: for `jeong` and
`iibce`, the image in `data/`, padded as the encoder did; for `gimpel`, the binary file
`17kB.tar.gz` of dt4dds-benchmark.

### Results

Each decoding run ends with one of these results: `1` success; `2` all source symbols inferred
but different from the source data (an incorrect strand reached the LT decoder); `0` not all
source symbols inferred; `-1` the file could not be read or decoded.

## Reproducing the paper

See [replication/README.md](replication/README.md).

## License

MIT, see [LICENSE](LICENSE).
