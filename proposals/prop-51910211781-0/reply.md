```hypothesis
Family: label-ebm — cyclic gradient boosting of an additive model over the card's per-byte bins
(Explainable Boosting Machine style: univariate bin tables + Newton leaf updates, then a few
pairwise-interaction tables on the highest-gain columns).
Why: Adult's signal is mostly additive in age/hours/capgain/education/etc. with a handful of strong
interactions (marital×education, occupation×hours); boosted bin tables capture this with far fewer
parameters than gbdt trees, and inference is a fixed handful of table lookups + adds per item
(~1-2k instructions), matching label-linear's cost while approaching/beating label-gbdt's accuracy.
What would show it does not: dev accuracy at or below 0.86 while costing more than ~2k Ir/item,
i.e. neither cheaper-than-gbdt-at-parity nor more accurate — then the interactions gbdt finds
are not representable by a few additive pair tables on this task.
```
```python
"""label-ebm: boosted additive bin tables (univariate + pairwise) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless: cyclic updates)
Training: Newton-step gradient boosting on per-byte histograms; first R1 univariate rounds over all
columns, then R2 pairwise rounds on the 4 highest-gain columns (6 pairs, bins coarsened 256->32 by >>3).
Weights: int32 magic 0x314D4245, d, npairs, C=1(logit); float32 T[d][256]; per pair: int32 i, j, float32 P[1024]."""
import json, struct, sys

import numpy as np

LR, LAM = 0.1, 4.0
R1, R2, TOPK = 300, 150, 4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    y = (y > 0).astype(np.float64)
    n = len(y)
    pos = y.mean()
    prior = math_logit(pos)
    F = np.full(n, prior)
    T = np.zeros((d, 256))
    gain = np.zeros(d)
    for _ in range(R1):
        for f in range(d):
            p = 1.0 / (1.0 + np.exp(-np.clip(F, -20, 20)))
            g = p - y
            h = p * (1.0 - p)
            G = np.bincount(X[:, f], weights=g, minlength=256)
            Hh = np.bincount(X[:, f], weights=h, minlength=256)
            val = -G / (Hh + LAM)
            F += LR * val[X[:, f]]
            T[f] += LR * val
            gain[f] += float(np.sum(G * G / (Hh + LAM)))
    top = list(np.argsort(-gain)[:TOPK])
    pairs = [(top[a], top[b]) for a in range(TOPK) for b in range(a + 1, TOPK)]
    PT = []
    for i, j in pairs:
        bi = (X[:, i] >> 3).astype(np.int32) * 32 + (X[:, j] >> 3)
        ptab = np.zeros(1024)
        for _ in range(R2):
            p = 1.0 / (1.0 + np.exp(-np.clip(F, -20, 20)))
            g = p - y
            h = p * (1.0 - p)
            G = np.bincount(bi, weights=g, minlength=1024)
            Hh = np.bincount(bi, weights=h, minlength=1024)
            val = -G / (Hh + LAM)
            F += LR * val[bi]
            ptab += LR * val
        PT.append((i, j, ptab))
    out = struct.pack("<4i", 0x314D4245, d, len(PT), 1)
    out += T.astype("<f4").tobytes()
    for i, j, ptab in PT:
        out += struct.pack("<2i", i, j) + ptab.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


def math_logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    import math as _m
    return _m.log(p / (1 - p))


if __name__ == "__main__":
    main()
```
```c
/* label-ebm: boosted additive bin tables. ./infer weights.bin in.rec N
 * Output: one byte per item, 1 if summed logit > 0 else 0.
 * Format: int32 magic 0x314D4245, d, npairs, C(=1); float32 T[d][256];
 * per pair: int32 i, j, float32 P[1024] (indexed (xi>>3)*32 + (xj>>3)). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, npairs, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&npairs, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x314D4245 || d < 1 || d > 4096 || npairs < 0 || npairs > 4096 || C != 1 ||
        nw != 16L + 4L * d * 256 + (long)npairs * (8 + 4L * 1024)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 16);
    const int32_t *pi = (const int32_t *)(wb + 16 + 4L * d * 256);
    const float *P = (const float *)(pi + 2L * npairs);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float acc = 0.0f;
        for (int j = 0; j < d; j++) acc += T[(long)j * 256 + xi[j]];
        for (int p = 0; p < npairs; p++) {
            int a = pi[2 * p], b = pi[2 * p + 1];
            acc += P[(long)p * 1024 + ((xi[a] >> 3) * 32 + (xi[b] >> 3))];
        }
        unsigned char out = acc > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```