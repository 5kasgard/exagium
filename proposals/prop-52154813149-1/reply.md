```hypothesis
Family: label-ebm — a cyclically boosted additive log-odds model (GA2M-style EBM) over the card's byte bins.
Each of the 14 byte columns gets a scalar per-bin contribution table; after main effects converge, the top K
feature pairs (chosen by a gradient-based interaction score on train) get 256x256 pair tables. Inference is a
sum of table lookups, so cost/item should be near label-linear (~700 Ir) while interactions should lift accuracy
to ~0.87, matching or beating label-gbdt (0.8664 at 7570 Ir/item). Deterministic: no RNG, pure bincount updates.
Failure signal: if dev accuracy stays below ~0.866 or clearly above label-linear's 0.8524 is not reached, the
pairwise terms are not capturing what trees capture, and the family does not earn its place.
```
```python
"""label-ebm: boosted additive log-odds (EBM/GA2M) over per-byte bin tables.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Model: score(x) = b + sum_j T[j][x_j] + sum_k P[k][x_a*256 + x_b] for K selected pairs.
Main effects trained by cyclic gradient boosting (bincount of gradient/hessian per bin), then pair tables
boosted on residuals. Binary tasks only (classes == 2).
Weights: int32 magic 0x54454231, d, K, zero; float32 b; float32 T[d][256]; int32 pairs[K][2];
float32 P[K][256*256]."""
import json, struct, sys

import numpy as np

EPOCHS, LR, LAM = 300, 0.2, 8.0          # main effects
EPOCHS2, LR2, LAM2, KPAIRS = 150, 0.1, 20.0, 6  # pairwise terms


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
    assert card["classes"] == 2, "label-ebm is binary"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)

    # ---- main effects: gradient boosting of per-bin tables ----
    p0 = min(max(y.mean(), 1e-6), 1 - 1e-6)
    b = float(np.log(p0 / (1 - p0)))
    S = np.full(n, b)
    T = np.zeros((d, 256))
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-S))
        g = p - y
        h = np.maximum(p * (1 - p), 1e-6)
        for j in range(d):
            G = np.bincount(X[:, j], weights=g, minlength=256)
            Hs = np.bincount(X[:, j], weights=h, minlength=256)
            upd = -G / (Hs + LAM)
            S += LR * upd[X[:, j]]
            T[j] += LR * upd

    # ---- pick K pairs by interaction score: cell gradient stat minus main-effect parts ----
    p = 1.0 / (1.0 + np.exp(-S))
    g, h = p - y, np.maximum(p * (1 - p), 1e-6)
    feat_stat = np.zeros(d)
    for j in range(d):
        G = np.bincount(X[:, j], weights=g, minlength=256)
        Hs = np.bincount(X[:, j], weights=h, minlength=256)
        feat_stat[j] = float((G * G / (Hs + 1.0)).sum())
    scores = []
    for a in range(d):
        for bb in range(a + 1, d):
            key = X[:, a] * 256 + X[:, bb]
            G = np.bincount(key, weights=g, minlength=65536)
            Hs = np.bincount(key, weights=h, minlength=65536)
            sc = float((G * G / (Hs + 1.0)).sum()) - feat_stat[a] - feat_stat[bb]
            scores.append((sc, a, bb))
    scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    pairs = [(a, bb) for _, a, bb in scores[:KPAIRS]]

    # ---- boost pair tables on residuals (cyclic, shared score) ----
    P = np.zeros((len(pairs), 65536))
    keys = [X[:, a] * 256 + X[:, bb] for a, bb in pairs]
    for _ in range(EPOCHS2):
        p = 1.0 / (1.0 + np.exp(-S))
        g, h = p - y, np.maximum(p * (1 - p), 1e-6)
        for k, key in enumerate(keys):
            G = np.bincount(key, weights=g, minlength=65536)
            Hs = np.bincount(key, weights=h, minlength=65536)
            upd = -G / (Hs + LAM2)
            S += LR2 * upd[key]
            P[k] += LR2 * upd

    out = struct.pack("<4i", 0x54454231, d, len(pairs), 0)
    out += struct.pack("<f", b)
    out += T.astype("<f4").tobytes()
    out += np.array(pairs, dtype="<i4").tobytes()
    out += P.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-ebm inference: ./infer weights.bin in.rec N
 * score = b + sum_j T[j][x_j] + sum_k P[k][x_a*256 + x_b]; output 1 if score > 0 else 0. */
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
    if (nw < 16 || memcmp(wb, "TEB1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K, zero;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    (void)zero;
    long expect = 16 + 4L + 4L * d * 256 + 8L * K + 4L * K * 65536;
    if (d < 1 || d > 4096 || K < 0 || K > 4096 || nw != expect) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *q = wb + 16;
    float b; memcpy(&b, q, 4); q += 4;
    const float *T = (const float *)q; q += 4L * d * 256;
    const int32_t *pairs = (const int32_t *)q; q += 8L * K;
    const float *P = (const float *)q;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s = b;
        for (int j = 0; j < d; j++) s += T[(long)j * 256 + xi[j]];
        for (int t = 0; t < K; t++) {
            int a = pairs[2 * t], c = pairs[2 * t + 1];
            s += P[(long)t * 65536 + xi[a] * 256 + xi[c]];
        }
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```