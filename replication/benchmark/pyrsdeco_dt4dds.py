"""pyrsdeco inside dt4dds-benchmark (Gimpel et al.): a clustering and a codec.

This module is imported from the environment of the benchmark (with dt4dds_benchmark
installed). The clustering and the decoder themselves run in the environment of
pyrsdeco (PYRSDECO_PYTHON, see paths.toml), through cluster_dt4dds.py and
pyrsdeco_cli.py, so the two environments are not mixed.

- PyRSDeco: our clustering stages (consensus "quality" for Cq,
  "majority" for Cm, "base" for Cb-). Reads of a length other than
  `length` are discarded; `add_quality` is added to every quality score (1 by default:
  the reads merged with NGmerge have quality 0).
- ClusteringWithFastq, DecodingWithFastq: the clustering and
  decoding pipelines of the benchmark, which also copy the FASTQ file next to the read
  file ({name}.fq next to {name}.txt) as reads.fq in the folder of the run, so that our
  clustering can use the quality scores. The other clusterings keep reading reads.txt.
- RSDecoFountain: the DNA Fountain codec of the benchmark (same encoding
  and parameters) with our decoding stage (python -m pyrsdeco decode): decoder "dq"
  (DQ with `threshold`) or "db" (Db). Strands of a length other than
  `read_length` are discarded and the first sequence_length bases of the others are used.
  If the consensus FASTQ (clusters.fq, written by PyRSDeco) is next to clusters.txt, it is
  used with its quality scores; otherwise the sequences are decoded without marks.
"""
import dataclasses
import os
import pathlib
import shutil

from dt4dds_benchmark.clustering.baseclustering import BaseClustering
from dt4dds_benchmark.codecs.fountain import DNAFountain
from dt4dds_benchmark.pipelines.clustering import Clustering
from dt4dds_benchmark.pipelines.decoding import Decoding
from dt4dds_benchmark.tools import SubProcess

HERE = pathlib.Path(__file__).resolve().parent
PYRSDECO_PYTHON = os.environ.get("PYRSDECO_PYTHON", "python")
CLUSTER_SCRIPT = HERE / "cluster_dt4dds.py"
CLI = HERE / "pyrsdeco_cli.py"
CONSENSUS = ("quality", "majority", "base")


def fastq_next_to(path) -> pathlib.Path:
    """{name}.txt -> {name}.fq"""
    return pathlib.Path(path).with_suffix(".fq")


@dataclasses.dataclass
class PyRSDeco(BaseClustering):
    """Clustering stage of pyrsdeco (see the module docstring)."""

    consensus: str = "quality"
    length: int = 0
    add_quality: int = 1
    constant_quality: str = "I"

    def __post_init__(self):
        super().__post_init__()
        if self.consensus not in CONSENSUS:
            raise ValueError(f"unknown consensus: {self.consensus!r} (options: {', '.join(CONSENSUS)})")
        if self.length <= 0:
            raise ValueError("the read length must be given (length > 0)")

    def _run_clustering(self, input_file: pathlib.Path, output_file: pathlib.Path, **kwargs):
        cmd = [PYRSDECO_PYTHON, str(CLUSTER_SCRIPT), str(input_file.resolve()), str(output_file.resolve()),
               "--consensus", self.consensus, "--length", str(self.length), "--add-quality", str(self.add_quality),
               "--constant-quality", self.constant_quality]
        return SubProcess(cmd, **kwargs)


class ClusteringWithFastq(Clustering):
    """Clustering pipeline that also copies the FASTQ file of the reads."""

    def _prepare_files(self):
        super()._prepare_files()
        fq = fastq_next_to(self.input_file)
        if fq.exists():
            shutil.copy(str(fq.resolve()), str(fastq_next_to(self.filepath_reads)))


@dataclasses.dataclass
class RSDecoFountain(DNAFountain):
    """DNA Fountain with the decoding stage of pyrsdeco (see the module docstring)."""

    decoder: str = "dq"
    threshold: int = 0
    read_length: int = 0

    def _run_decoding(self, sequence_file: pathlib.Path, output_file: pathlib.Path, **kwargs):
        if self.rs != 2 or self.header_size != 4:
            raise ValueError("the decoder of pyrsdeco requires 2 RS bytes and a 4-byte seed")
        fq = fastq_next_to(sequence_file)
        source = fq if fq.exists() else pathlib.Path(sequence_file)
        cmd = [PYRSDECO_PYTHON, str(CLI), "decode", str(source.resolve()), "--output", str(output_file.resolve()),
               "--file-size", str(int(self.file_size)),
               "--read-length", str(self.read_length or self.sequence_length),
               "--code", "gimpel", "--payload-bytes", str(self.size), "--K", str(self.chunk_size),
               "--c", str(self.c_dist), "--delta", str(self.delta),
               "--decoder", self.decoder, "--threshold", str(self.threshold), "--processes", "1"]
        return SubProcess(cmd, **kwargs)


class DecodingWithFastq(Decoding):
    """Decoding pipeline that also copies the FASTQ file of the reads."""

    def _prepare_files(self):
        super()._prepare_files()
        fq = fastq_next_to(self.read_file)
        if fq.exists():
            shutil.copy(str(fq.resolve()), str(fastq_next_to(self.filepath_reads)))
