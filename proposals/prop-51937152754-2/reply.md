```hypothesis
Family: "label-hashgram" — a discriminative hashed log-linear character model (logistic regression over
signed-hashed suffix n-grams of every length 1..16 plus prefix n-grams of length 1..3, trained full-batch
with Adam in numpy). Unlike generative Kneser-Ney (label-kn), it learns discriminative per-feature class
weights jointly across all context lengths, so long-context evidence and short-context backoff are weighted
by training signal rather than fixed count heuristics; the hash trick needs no vocab in the weights file.
Why it should do well: char next-step prediction is dominated by suffix n-gram statistics; a max-ent/suffix-
组合 model typically matches or beats interpolated KN (Chen & Goodman's own comparisons), and here it also
adds prefix features KN lacks. Inference is ~19 table lookups + 19*65 adds: far cheaper than label-gbdt and
comparable to label-kn-lut. Falsifier: if dev accuracy is <= 0.5157 (label-kn) or per-item cost exceeds it,
the discriminative weighting does not pay off on this task and the family fails its goal.
```

```python
"""Hashed suffix n-gram log-linear ("hashgram") for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free, single thread)
Features: for each item, signed-hashed FNV-1a of every suffix (lengths 1..NSUF) and prefix (lengths 1..NPRE)
of the d-byte context. Multinomial logistic regression, full-batch Adam over the touched hash rows only.
weights.bin: int32 magic 0x48474C31, d, C, M, NSUF, NPRE; float32 W[M*C] row-major, bias[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x48474C31
M = 1 << 19
NSUF, NPRE = 16, 3
EPOCHS, LR, L2 = 500, 0.05, 1e-6
B1, B2, EPS = 0.9, 0.99, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv(sub):
    """Vectorized FNV-1a over each row of an (n, L) uint8 array -> uint32."""
    h = np.full(sub.shape[0], 0x811C9DC5, np.uint32)
    for j in range(sub.shape[1]):
        h = (h ^ sub[:, j].astype(np.uint32)) * np.uint32(16777619)
    return h


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    idxs, signs = [], []
    for L in range(1, NSUF + 1):
        h = fnv(X[:, d - L:])
        idxs.append(h & np.uint32(M - 1))
        h2 = h * np.uint32(2654435761)
        signs.append(np.where(h2 >> np.uint32(31), -1.0, 1.0).astype(np.float32))
    for L in range(1, NPRE + 1):
        h = fnv(X[:, :L]) ^ np.uint32(0x9E3779B9)
        idxs.append(h & np.uint32(M - 1))
        h2 = h * np.uint32(2654435761)
        signs.append(np.where(h2 >> np.uint32(31), -1.0, 1.0).astype(np.float32))
    F = NSUF + NPRE
    IDX = np.stack(idxs, axis=1)                      # (n, F) uint32
    VS = np.stack(signs, axis=1)                      # (n, F) float32, values +-1

    touched = np.unique(IDX)
    u = len(touched)
    pos = np.searchsorted(touched, IDX.reshape(-1)).astype(np.int32).reshape(n, F)

    Wt = np.zeros((u, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(Wt); vW = np.zeros_like(Wt)
    mb = np.zeros(C, np.float32); vb = np.zeros(C, np.float32)

    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0
    S = np.empty((n, C), np.float32)
    Gt = np.empty((u, C), np.float32)

    for e in range(1, EPOCHS + 1):
        S[:] = b
        for f in range(F):
            S += VS[:, f:f + 1] * Wt[pos[:, f]]
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        dP = (P - Y) * (1.0 / n)
        gb = dP.sum(axis=0)
        Gt[:] = 0.0
        for f in range(F):
            np.add.at(Gt, pos[:, f], VS[:, f:f + 1] * dP)
        Gt += L2 * Wt
        bc1 = 1.0 - B1 ** e
        bc2 = 1.0 - B2 ** e
        mW *= B1; mW += (1.0 - B1) * Gt
        vW *= B2; vW += (1.0 - B2) * (Gt * Gt)
        Wt -= LR * (mW / bc1) / (np.sqrt(vW / bc2) + EPS)
        mb *= B1; mb += (1.0 - B1) * gb
        vb *= B2; vb += (1.0 - B2) * (gb * gb)
        b -= LR * (mb / bc1) / (np.sqrt(vb / bc2) + EPS)

    Wd = np.zeros((M, C), np.float32)
    Wd[touched] = Wt
    out = struct.pack("<6i", MAGIC, d, C, M, NSUF, NPRE)
    out += Wd.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Hashed suffix n-gram log-linear ("hashgram"): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x48474C31, d, C, M, NSUF, NPRE;
 * float32 W[M][C] row-major, then bias[C]. Size must match exactly. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x48474C31u

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static uint32_t fnv(const unsigned char *p, int L) {
    uint32_t h = 0x811C9DC5u;
    for (int j = 0; j < L; j++) { h ^= p[j]; h *= 16777619u; }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], M = hd[3], NSUF = hd[4], NPRE = hd[5];
    if (d < 1 || C < 1 || C > 256 || M < 1 || (M & (M - 1)) != 0 || NSUF < 0 || NPRE < 0 ||
        nw != 24 + 4L * ((long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 6), *bias = W + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    if (!sc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int f = 0; f < NSUF + NPRE; f++) {
            uint32_t h = (f < NSUF) ? fnv(xi + d - 1 - f, f + 1)
                                    : (fnv(xi, f - NSUF + 1) ^ 0x9E3779B9u);
            uint32_t idx = h & (uint32_t)(M - 1);
            uint32_t h2 = h * 2654435761u;
            float v = (h2 >> 31) ? -1.0f : 1.0f;
            const float *row = W + (long)idx * C;
            for (int c = 0; c < C; c++) sc[c] += v * row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```