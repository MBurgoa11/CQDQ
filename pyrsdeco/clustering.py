"""Clustering stage: clusters of reads and their consensus strands.

Input: a FASTQ file. All sequences must have the expected length
(152 bases for the Jeong et al. and IIBCE data sets, 120 for Gimpel et al.);
reads with 'N' are discarded. Output: a consensus FASTQ (see consensus.py), with
the strands in the order in which the decoder reads them.

Three clustering stages are implemented (option --clustering):

base (C_b, with --discard; C_b-, without it)
    The clustering stage of the original algorithm of Jeong et al.:
    1. For each read, the product of the success probabilities of its bases
       (readQ) is computed.
    2. Each read joins the cluster of the first previous read at Hamming
       distance <= 2 and merges the other clusters at that distance.
    3. Stable sort by cluster, then by cluster size (decreasing); clusters of a
       single read are sorted by readQ (decreasing).
    4. Optionally (--discard K1 K2 K3 K4), each single-read cluster whose
       minimum Hamming distance to the reads of the clusters of 2 or more reads
       satisfies K1 <= d <= K2 or K3 <= d <= K4 is discarded.
    5. Majority consensus at each position; with a tie, each read keeps its
       base. A cluster with some tie is written read by read (marked "tie");
       otherwise a single strand is written. Each strand keeps the input
       qualities of its read (the first one of the cluster).

majority (C_m) and quality (C_q)
    The proposed clustering stages:
    1-3. As steps 1 to 3 of base (without the sorting of single-read clusters).
    4. Consensus at each position within each cluster: the likelihood of each
       of the four bases is the product, over the reads, of q if the read shows
       that base and (1 - q)/3 otherwise, where q is the success probability of
       the read's base; the posterior probability normalizes over the four
       bases. With quality, the winner is the base with the largest posterior;
       with majority, the base shown by most reads. If there is a single
       winner all the reads of the cluster take it; with a tie, each read keeps
       its base. Each read keeps the posterior probability of its base (in a
       single-read cluster, its q).
    5. Re-clustering by exact equality (which splits the clusters without
       consensus), looking only at the previous reads within a window of the
       size of the previous cluster, and new sort by size; clusters of a single
       read are sorted by readQ (decreasing).
    6. One strand per cluster, with the posterior probability of each base
       converted to an integer quality (consensus.integer_qualities).

--add-quality N adds N to every input quality (Q becomes Q + N). It is used
with the Gimpel et al. reads, merged with NGmerge, which have quality 0: with
Q0 the success probability is 0 and, in the quality consensus, a single Q0 read
makes impossible the base it shows, even if all the other reads show it.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from .consensus import MAX_QUALITY, fastq_text, integer_qualities

DEFAULT_LENGTH = 152
MIN_DISTANCE = 2
QUALITY_LEVELS = 45 

QSCORE = np.array([1.0 - 10.0 ** (i / -10.0) for i in range(QUALITY_LEVELS)])

_A, _C, _G, _T, _N = (ord(c) for c in "ACGTN")

METHODS = ("base", "majority", "quality")


@dataclass
class ClusteringResult:
    reads: int              # records in the input FASTQ
    reads_without_n: int    # reads used (without 'N')
    strands: int            # consensus strands written
    ties: int               # consensus positions without a single winning base
    method: str = "quality"
    # base clustering only
    clusters: int = 0       # clusters
    tie_clusters: int = 0   # clusters with some tie, written read by read
    tie_strands: int = 0    # strands written from those clusters
    discard: tuple[int, int, int, int] | None = None  # K1..K4
    discarded: int = 0      # single-read clusters discarded

    def summary(self) -> str:
        text = f"{self.reads_without_n} reads -> {self.strands} strands ({self.method} clustering, {self.ties} ties"
        if self.method == "base":
            text += (f"; {self.clusters - self.discarded} clusters, {self.tie_clusters} with ties written read by "
                     f"read as {self.tie_strands} strands")
            if self.discard is not None:
                text += f"; discard {' '.join(map(str, self.discard))}: {self.discarded} single reads discarded"
        return text + ")"


# ------------------------------------------------------------------ reading

def read_fastq(path, length: int = DEFAULT_LENGTH, add_quality: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (sequences, quality indices, total records), without the reads with 'N'.

    Reads 4 lines per record. All reads must have the given length. add_quality
    is added to every quality index.
    """
    lines = Path(path).read_bytes().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) % 4 != 0:
        raise ValueError(f"{path}: {len(lines)} lines is not a multiple of 4 (a FASTQ record has 4 lines)")
    total = len(lines) // 4
    seq, qual = [], []
    for r in range(total):
        header, s, plus, q = lines[4 * r:4 * r + 4]
        if not header.startswith(b"@") or not plus.startswith(b"+"):
            raise ValueError(f"{path}: record {r + 1} (line {4 * r + 1}) does not have the expected FASTQ "
                             "format ('@header', sequence, '+', quality)")
        s, q = s.strip(), q.strip()
        if len(s) != length or len(q) != length:
            raise ValueError(f"{path}: record {r + 1} has length {len(s)}/{len(q)} (expected {length})")
        if b"N" in s:
            continue
        seq.append(s)
        qual.append(q)
    seq_arr = np.frombuffer(b"".join(seq), dtype=np.uint8).reshape(-1, length).copy()
    idx = np.frombuffer(b"".join(qual), dtype=np.uint8).reshape(-1, length).astype(np.int64) - 33
    if idx.size and idx.min() < 0:
        raise ValueError(f"{path}: quality character below '!' (quality 0)")
    idx += add_quality
    if idx.size and (idx.min() < 0 or idx.max() >= QUALITY_LEVELS):
        raise ValueError(f"{path}: quality outside the supported range (0 to {QUALITY_LEVELS - 1}"
                         f"{f', after adding {add_quality}' if add_quality else ''})")
    return seq_arr, idx, total


# --------------------------------------------------------------- numba core

@njit(cache=True)
def _read_quality(idx, table):
    m = idx.shape[0]
    out = np.empty(m)
    for r in range(m):
        prod = 1.0
        for j in range(idx.shape[1]):
            prod *= table[idx[r, j]]
        out[r] = prod
    return out


@njit(cache=True)
def _distance_up_to(a, b, limit):
    d = 0
    for j in range(a.shape[0]):
        if a[j] != b[j]:
            d += 1
            if d > limit:
                return d
    return d


@njit(cache=True)
def _merge(oc, cnt, r, neighbors, count):
    oc[r] = oc[neighbors[0]]
    cnt[oc[r]] += 1
    for t in range(1, count):
        target = oc[neighbors[t]]
        if target != oc[r]:
            cnt[oc[r]] += cnt[target]
            cnt[target] = 0
            for j in range(r):
                if oc[j] == target:
                    oc[j] = oc[r]


@njit(cache=True)
def _cluster_hamming(seq, limit):
    m = seq.shape[0]
    oc = np.zeros(m, np.int64)
    cnt = np.zeros(m, np.int64)
    neighbors = np.empty(m, np.int64)
    following = 0
    for r in range(m):
        count = 0
        for i in range(r):
            if _distance_up_to(seq[r], seq[i], limit) <= limit:
                neighbors[count] = i
                count += 1
        if count > 0:
            _merge(oc, cnt, r, neighbors, count)
        else:
            oc[r] = following
            cnt[following] += 1
            following += 1
    return oc, cnt


@njit(cache=True)
def _recluster_equal(seq, previous_cnt):
    m = seq.shape[0]
    oc = np.zeros(m, np.int64)
    cnt = np.zeros(m, np.int64)
    neighbors = np.empty(m, np.int64)
    following = 0
    for r in range(m):
        start = r - previous_cnt[r] if r - previous_cnt[r] >= 0 else 0
        count = 0
        for i in range(start, r):
            if _distance_up_to(seq[r], seq[i], 0) == 0:
                neighbors[count] = i
                count += 1
        if count > 0:
            _merge(oc, cnt, r, neighbors, count)
        else:
            oc[r] = following
            cnt[following] += 1
            following += 1
    return oc, cnt


@njit(cache=True)
def _max4(a, b, c, d):
    x = a if a > b else b
    y = c if c > d else d
    return x if x > y else y


@njit(cache=True)
def _consensus(seq, qs, cnt, majority):
    """Modifies seq and qs in place; returns the number of positions without a single winner.

    The four bases take part in the normalization, also those that no read shows:
    each read contributes q if it shows that base and (1 - q)/3 otherwise. By
    quality, the base with the largest posterior probability wins; with
    majority=True, the one shown by most reads. If there is a single winner all
    the reads take it; with a tie, each read keeps its base (the re-clustering by
    equality separates them later). Each read keeps the posterior probability of
    its base.
    """
    m, length = seq.shape
    bases = np.array([_A, _C, _G, _T], np.uint8)
    logf = np.zeros(4)
    votes = np.zeros(4, np.int64)
    ties = 0
    i = 0
    while i < m:
        c = cnt[i]
        if c == 1:
            # with a single read the posterior probability is exactly its q: it is left
            # as is, because computing it adds a rounding error right at the boundary
            # between two integer qualities
            i += 1
            continue
        for j in range(length):
            for b in range(4):
                logf[b] = 0.0
                votes[b] = 0
            for k in range(c):
                q = qs[i + k, j]
                log_q = math.log(q)
                log_err = math.log((1.0 - q) / 3.0)
                base = seq[i + k, j]
                for b in range(4):
                    if base == bases[b]:
                        logf[b] += log_q
                        votes[b] += 1
                    else:
                        logf[b] += log_err
            log_max = _max4(logf[0], logf[1], logf[2], logf[3])
            votes_max = max(max(votes[0], votes[1]), max(votes[2], votes[3]))
            winners = 0
            winner = 0
            for b in range(4):
                if (votes[b] == votes_max) if majority else (logf[b] == log_max):
                    winners += 1
                    winner = bases[b]
            total = 0.0
            for b in range(4):
                total += math.exp(logf[b] - log_max)
            log_acc = log_max + math.log(total)
            if winners != 1:
                ties += 1
            for k in range(c):
                if winners == 1:
                    seq[i + k, j] = winner
                base = seq[i + k, j]
                for b in range(4):
                    if base == bases[b]:
                        qs[i + k, j] = math.exp(logf[b] - log_acc)
                        break
        i += c
    return ties


@njit(cache=True)
def _consensus_base(seq, cnt):
    """Majority consensus of the original clustering stage. Modifies seq in place and returns
    (reads to write, in order; whether each one comes from a cluster with a tie;
    [positions with a tie, clusters, clusters with a tie, strands from clusters with a tie])."""
    m, length = seq.shape
    bases = np.array([_A, _C, _G, _T], np.uint8)
    votes = np.zeros(4, np.int64)
    write = np.empty(m, np.int64)
    tie = np.zeros(m, np.bool_)
    counters = np.zeros(4, np.int64)
    h = 0
    i = 0
    while i < m:
        c = cnt[i]
        counters[1] += 1
        ties = 0
        for j in range(length):
            for b in range(4):
                votes[b] = 0
            for k in range(c):
                for b in range(4):
                    if seq[i + k, j] == bases[b]:
                        votes[b] += 1
            votes_max = max(max(votes[0], votes[1]), max(votes[2], votes[3]))
            winners = 0
            winner = 0
            for b in range(4):
                if votes[b] == votes_max:
                    winners += 1
                    winner = bases[b]
            if winners != 1:
                ties += 1
            else:
                for k in range(c):
                    seq[i + k, j] = winner
        counters[0] += ties
        if ties == 0:
            write[h] = i
            h += 1
        else:
            counters[2] += 1
            counters[3] += c
            for k in range(c):
                write[h] = i + k
                tie[h] = True
                h += 1
        i += c
    return write[:h], tie[:h], counters


@njit(cache=True)
def _minimum_distances(seq, rows, up_to, floor):
    """For each row r of rows, the minimum Hamming distance between seq[r] and seq[0..up_to-1];
    seq.shape[1] if up_to = 0, as in the original clustering stage. The search of each row stops
    when it goes below floor: from there on, it only matters that it is smaller than floor."""
    out = np.empty(rows.shape[0], np.int64)
    length = seq.shape[1]
    for t in range(rows.shape[0]):
        r = rows[t]
        best = length
        for i in range(up_to):
            if best == 0 or best < floor:
                break
            d = _distance_up_to(seq[r], seq[i], best - 1)
            if d < best:
                best = d
        out[t] = best
    return out


# ------------------------------------------------------------------ assembly

def _stable_order(key: np.ndarray, descending: bool = False) -> np.ndarray:
    return np.argsort(-key if descending else key, kind="stable")


@dataclass
class Consensus:
    """The strands written by the clustering stage, in order."""
    bases: np.ndarray          # (strands, length): ASCII codes of A, C, G, T
    probabilities: np.ndarray  # (strands, length): posterior probability of each base
    sizes: np.ndarray          # (strands,): reads in the cluster of each strand
    input_qualities: np.ndarray | None = None  # base clustering: qualities of the read (Phred)
    tie: np.ndarray | None = None              # base clustering: strands of clusters without consensus

    def qualities(self) -> np.ndarray:
        if self.input_qualities is not None:
            return np.minimum(self.input_qualities, MAX_QUALITY)
        return integer_qualities(self.probabilities)

    def fastq(self) -> str:
        return fastq_text(self.bases, self.qualities(), self.sizes, self.tie)


def cluster_reads(seq: np.ndarray, idx: np.ndarray, total: int,
                  method: str = "quality") -> tuple[Consensus, ClusteringResult]:
    """Cm (method "majority") or Cq (method "quality") on reads without 'N'."""
    if method not in ("majority", "quality"):
        raise ValueError(f"unknown consensus method: {method!r}")
    m = seq.shape[0]
    read_q = _read_quality(idx, QSCORE)

    oc, cluster_size = _cluster_hamming(seq, MIN_DISTANCE)
    order = _stable_order(oc)
    order = order[_stable_order(cluster_size[oc[order]], descending=True)]
    seq = seq[order].copy()
    qs = QSCORE[idx[order]]
    read_q = read_q[order]
    cnt = cluster_size[oc[order]]

    ties = int(_consensus(seq, qs, cnt, method == "majority"))

    oc2, cluster_size2 = _recluster_equal(seq, cnt)
    order = _stable_order(oc2)
    order = order[_stable_order(cluster_size2[oc2[order]], descending=True)]
    cnt2 = cluster_size2[oc2[order]]
    singles = np.flatnonzero(cnt2 == 1)
    if singles.size == 0:
        raise ValueError("there are no single-read clusters (the original has undefined behavior)")
    first_single = int(singles[0])
    tail = order[first_single:]
    order = np.concatenate([order[:first_single], tail[_stable_order(read_q[tail], descending=True)]])
    seq, qs, cnt2 = seq[order], qs[order], cluster_size2[oc2[order]]

    representatives = []
    i = 0
    while i < m:
        representatives.append(i)
        i += int(cnt2[i])
    representatives = np.array(representatives, np.int64)
    consensus = Consensus(seq[representatives].copy(), qs[representatives].copy(), cnt2[representatives].copy())
    return consensus, ClusteringResult(total, m, len(representatives), ties, method)


def discarded_singles(seq: np.ndarray, write: np.ndarray, first_single: int,
                      discard: tuple[int, int, int, int]) -> np.ndarray:
    """Discard of single reads. seq: sorted reads, already modified by the consensus; write: the 
    rows written; first_single: first row of the single-read clusters. Returns the mask of write 
    with the discarded rows: the single reads with K1 <= d <= K2 or K3 <= d <= K4, where d is 
    their minimum distance."""
    k1, k2, k3, k4 = discard
    out = np.zeros(write.shape[0], np.bool_)
    ranges = [(a, b) for a, b in ((k1, k2), (k3, k4)) if a <= b]
    if not ranges:
        return out
    singles = write >= first_single
    floor = min(a for a, _ in ranges)
    d = _minimum_distances(seq, write[singles], first_single, floor)
    in_range = np.zeros(d.shape[0], np.bool_)
    for a, b in ranges:
        in_range |= (a <= d) & (d <= b)
    out[singles] = in_range
    return out


def cluster_reads_base(seq: np.ndarray, idx: np.ndarray, total: int,
                       discard: tuple[int, int, int, int] | None = None) -> tuple[Consensus, ClusteringResult]:
    """Cb (with discard = (K1, K2, K3, K4)) or Cb- (without discard)."""
    m = seq.shape[0]
    read_q = _read_quality(idx, QSCORE)
    oc, cluster_size = _cluster_hamming(seq, MIN_DISTANCE)
    order = _stable_order(oc)
    order = order[_stable_order(cluster_size[oc[order]], descending=True)]
    cnt = cluster_size[oc[order]]
    singles = np.flatnonzero(cnt == 1)
    if singles.size == 0:
        raise ValueError("there are no single-read clusters (the original has undefined behavior)")
    first_single = int(singles[0])
    tail = order[first_single:]
    order = np.concatenate([order[:first_single], tail[_stable_order(read_q[tail], descending=True)]])
    seq = seq[order].copy()
    idx = idx[order]
    cnt = cluster_size[oc[order]]
    write, tie, counters = _consensus_base(seq, cnt)
    discarded = 0
    if discard is not None:
        discard = tuple(int(x) for x in discard)
        out = discarded_singles(seq, write, first_single, discard)
        discarded = int(out.sum())
        write, tie = write[~out], tie[~out]
    consensus = Consensus(seq[write].copy(), QSCORE[idx[write]], cnt[write].copy(), idx[write].copy(), tie)
    result = ClusteringResult(total, m, len(write), int(counters[0]), "base", clusters=int(counters[1]),
                              tie_clusters=int(counters[2]), tie_strands=int(counters[3]), discard=discard,
                              discarded=discarded)
    return consensus, result


def cluster_file(reads_path, output_path, method: str = "quality", length: int = DEFAULT_LENGTH,
                 add_quality: int = 0, discard: tuple[int, int, int, int] | None = None) -> ClusteringResult:
    """Clustering of a FASTQ file of reads: writes the consensus FASTQ to output_path.
    method: "base", "majority" or "quality"; discard (K1, K2, K3, K4) only with "base"."""
    if method not in METHODS:
        raise ValueError(f"unknown clustering: {method!r} (options: {', '.join(METHODS)})")
    if discard is not None and method != "base":
        raise ValueError("the discard K1..K4 only exists in the base clustering")
    reads = read_fastq(reads_path, length, add_quality)
    if method == "base":
        consensus, result = cluster_reads_base(*reads, discard=discard)
    else:
        consensus, result = cluster_reads(*reads, method=method)
    Path(output_path).write_text(consensus.fastq())
    return result


def cluster_task(arguments: tuple) -> tuple:
    """For parallel runs: (reads, output[, method[, length[, add_quality[, discard]]]]) ->
    (output, result or None, seconds, error)."""
    reads_path, output_path, *options = arguments
    start = time.time()
    try:
        return output_path, cluster_file(reads_path, output_path, *options), time.time() - start, None
    except Exception as e:  # reported; the other files go on
        return output_path, None, time.time() - start, f"{type(e).__name__}: {e}"
