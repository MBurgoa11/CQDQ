"""Alignment of reads and consensus strands against the encoding oligos (Supplementary Sections S4 and S6).

Each sequence is aligned against the oligos that share the most k-mers with it (k = 14, taken every
STEP bases; the CANDIDATES oligos with most shared k-mers), by edit distance with unit costs, and is
assigned to the candidate at minimum distance (the first one in order of shared k-mers if several).
The 3' end is free: the alignment ends at the last base of the sequence or at the last base of the
oligo, and what is left of the other one is not counted as an error (the IIBCE reads are all cut to
152 nt, so an insertion pushes the last bases of the oligo out of the read). Among the optimal
alignments, the traceback prefers substitutions, then deletions, then insertions. A sequence is
aligned if its distance is at most MAX_DISTANCE (about 20% of the oligo length).

align() returns, for each sequence: the assigned oligo (0-based line of the oligos file, -1 if no
candidate), the edit distance (-1 if no candidate) and the numbers of substitutions, insertions
(bases of the sequence not in the oligo), deletions (bases of the oligo missing in the sequence) and
oligo bases covered by the alignment.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange, set_num_threads

K = 14
STEP = 2            # k-mers are taken at the positions 0, STEP, 2 STEP, ... of the sequence
CANDIDATES = 3
MAX_HITS = 64       # occurrences considered per k-mer
MAX_VOTES = 512     # distinct oligos voted per sequence
MAX_DISTANCE = 30
QMAX = 93           # highest Phred quality of a FASTQ file ('~')
CORRECT, WRONG, OUTSIDE = 0, 1, 2  # labels of the bases of a sequence (WRONG: substituted or inserted)


@njit(cache=True)
def _code(b):
    if b == 65:
        return 0
    if b == 67:
        return 1
    if b == 71:
        return 2
    if b == 84:
        return 3
    return -1


@njit(cache=True)
def _kmer(a, start):
    c = 0
    for t in range(start, start + K):
        v = _code(a[t])
        if v < 0:
            return -1
        c = c * 4 + v
    return c


@njit(cache=True)
def fastq_records(buf):
    """Start and length of the sequence line and start of the quality line of each record."""
    lines = 0
    for p in range(len(buf)):
        if buf[p] == 10:
            lines += 1
    if len(buf) and buf[len(buf) - 1] != 10:
        lines += 1
    records = lines // 4
    start = np.empty(records, np.int64)
    length = np.empty(records, np.int32)
    quality = np.empty(records, np.int64)
    line, begin = 0, 0
    for p in range(len(buf) + 1):
        if p == len(buf) or buf[p] == 10:
            r = line // 4
            if r < records:
                if line % 4 == 1:
                    start[r] = begin
                    length[r] = p - begin
                elif line % 4 == 3:
                    quality[r] = begin
            line += 1
            begin = p + 1
    return start, length, quality


@njit(cache=True)
def kmer_index(oligos):
    """All the k-mers of the oligos (sorted codes) and the oligo of each one."""
    m, L = oligos.shape
    codes = np.empty(m * (L - K + 1), np.int64)
    ids = np.empty(m * (L - K + 1), np.int32)
    t = 0
    for o in range(m):
        for p in range(L - K + 1):
            c = _kmer(oligos[o], p)
            if c >= 0:
                codes[t] = c
                ids[t] = o
                t += 1
    order = np.argsort(codes[:t], kind="mergesort")
    return codes[:t][order], ids[:t][order]


@njit(cache=True)
def _first(codes, c):
    lo, hi = 0, len(codes)
    while lo < hi:
        mid = (lo + hi) // 2
        if codes[mid] < c:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _candidates(a, s0, n, codes, ids, cand, votes, best):
    nc = 0
    for p in range(0, n - K + 1, STEP):
        c = _kmer(a, s0 + p)
        if c < 0:
            continue
        idx = _first(codes, c)
        hits = 0
        while idx < len(codes) and codes[idx] == c and hits < MAX_HITS:
            o = ids[idx]
            found = False
            for q in range(nc):
                if cand[q] == o:
                    votes[q] += 1
                    found = True
                    break
            if not found and nc < MAX_VOTES:
                cand[nc] = o
                votes[nc] = 1
                nc += 1
            idx += 1
            hits += 1
    k = 0
    for _ in range(CANDIDATES):
        top, qm = 0, -1
        for q in range(nc):
            if votes[q] > top:
                top, qm = votes[q], q
        if qm < 0:
            break
        best[k] = cand[qm]
        votes[qm] = -1
        k += 1
    return k


@njit(cache=True)
def _align(a, s0, n, o, L, D, labels):
    """(distance, substitutions, insertions, deletions, covered oligo bases) of the optimal alignment of
    a[s0:s0+n] with the oligo o; labels[t] gets the label of base t of the sequence."""
    if n == L:
        h = 0
        for t in range(L):
            if a[s0 + t] != o[t]:
                h += 1
                if h > 1:
                    break
        if h <= 1:
            for t in range(L):
                labels[t] = WRONG if a[s0 + t] != o[t] else CORRECT
            return h, h, 0, 0, L
    W = L + 1
    for j in range(W):
        D[j] = j
    for i in range(1, n + 1):
        D[i * W] = i
        ri = a[s0 + i - 1]
        for j in range(1, W):
            d = D[(i - 1) * W + j - 1] + (1 if ri != o[j - 1] else 0)
            u = D[(i - 1) * W + j] + 1
            if u < d:
                d = u
            u = D[i * W + j - 1] + 1
            if u < d:
                d = u
            D[i * W + j] = d
    ei, ej = n, L
    best = D[n * W + L]
    for j in range(L - 1, -1, -1):
        if D[n * W + j] < best:
            best, ei, ej = D[n * W + j], n, j
    for i in range(n - 1, -1, -1):
        if D[i * W + L] < best:
            best, ei, ej = D[i * W + L], i, L
    for t in range(ei, n):
        labels[t] = OUTSIDE
    i, j = ei, ej
    sub = ins = dele = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            dif = 1 if a[s0 + i - 1] != o[j - 1] else 0
            if D[i * W + j] == D[(i - 1) * W + j - 1] + dif:
                labels[i - 1] = WRONG if dif else CORRECT
                sub += dif
                i -= 1
                j -= 1
                continue
        if j > 0 and D[i * W + j] == D[i * W + j - 1] + 1:
            dele += 1
            j -= 1
        else:
            labels[i - 1] = WRONG
            ins += 1
            i -= 1
    return best, sub, ins, dele, ej


@njit(parallel=True, cache=True)
def _align_all(buf, start, length, quality, oligos, codes, ids, threads):
    N = len(start)
    L = oligos.shape[1]
    maxn = 1
    for r in range(N):
        if length[r] > maxn:
            maxn = length[r]
    res = np.empty((N, 6), np.int32)  # oligo, distance, substitutions, insertions, deletions, covered
    hist = np.zeros((threads, 2, QMAX + 1), np.int64)  # bases of aligned sequences and correct ones, by quality
    for h in prange(threads):
        D = np.empty((maxn + 1) * (L + 1), np.int32)
        labels = np.empty(maxn + 1, np.int8)
        cand = np.empty(MAX_VOTES, np.int32)
        votes = np.empty(MAX_VOTES, np.int32)
        best = np.empty(CANDIDATES, np.int32)
        for r in range(h, N, threads):
            s0, n = start[r], length[r]
            k = _candidates(buf, s0, n, codes, ids, cand, votes, best)
            res[r, 0], res[r, 1] = -1, -1
            res[r, 2] = res[r, 3] = res[r, 4] = res[r, 5] = 0
            top = 1 << 30
            for q in range(k):
                d, s, i, e, b = _align(buf, s0, n, oligos[best[q]], L, D, labels)
                if d < top:
                    top = d
                    res[r, 0], res[r, 1], res[r, 2], res[r, 3], res[r, 4], res[r, 5] = best[q], d, s, i, e, b
                    if d == 0:
                        break
            if quality[0] >= 0 and res[r, 0] >= 0 and res[r, 1] <= MAX_DISTANCE:
                _align(buf, s0, n, oligos[res[r, 0]], L, D, labels)
                for t in range(n):
                    v = np.int64(buf[quality[r] + t]) - 33
                    hist[h, 0, v] += 1
                    if labels[t] == CORRECT:
                        hist[h, 1, v] += 1
    return res, hist.sum(axis=0)


def align(buf: np.ndarray, start: np.ndarray, length: np.ndarray, oligos: np.ndarray, threads: int,
          quality: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Aligns the sequences buf[start[r]:start[r] + length[r]] (bytes) against the oligos (one row per
    oligo). Returns an array with one row per sequence (oligo, distance, substitutions, insertions,
    deletions, covered oligo bases) and, if quality gives the start of the quality line of each sequence,
    the number of bases of the aligned sequences and of correct ones, by Phred quality (2 x 94 array)."""
    set_num_threads(threads)
    codes, ids = kmer_index(oligos)
    q = np.full(1, -1, np.int64) if quality is None else quality.astype(np.int64)
    res, hist = _align_all(buf, start.astype(np.int64), length.astype(np.int32), q, oligos, codes, ids, threads)
    return res, (None if quality is None else hist)


def align_strands(strands: np.ndarray, oligos: np.ndarray, threads: int) -> np.ndarray:
    """align() for the rows of an array of bases (one strand per row, all of the same length)."""
    n, length = strands.shape
    buf = np.ascontiguousarray(strands, np.uint8).reshape(-1)
    return align(buf, np.arange(n, dtype=np.int64) * length, np.full(n, length, np.int32), oligos, threads)[0]
