```hypothesis
Family: label-poly2 — a quadratic (degree-2) softmax classifier exported as per-pixel-pair lookup tables.
For optdigits, digit identity depends strongly on joint co-occurrences of ink in adjacent regions
(strokes, holes), which a purely linear table model (label-linear, 0.9613) cannot express; the full
quadratic kernel over 64 pixels captures exactly these interactions while staying in the same cheap
table-lookup inference regime. I select the 256 pixel pairs with highest mutual information with the
label (deterministic, computed on train), fit multinomial logistic regression on one-hot pair
indicators with Adam, and export each pair as a 17x17xC float32 table, so inference is 256 lookups +
adds, far cheaper than GBDT's 41743 Ir/item. Success: dev accuracy >= ~0.98 at well under GBDT's
cost. Failure signal: dev accuracy near label-linear (~0.96) would show pair interactions add
nothing beyond the linear term here.
```
```python
"""label-poly2: quadratic softmax over selected pixel pairs, exported as per-pair 17x17xC lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pairs are chosen by mutual information between the joint (xj, xi) counts and the label, on the training
records (deterministic tie-break by pair index). Multinomial logistic regression with Adam, L2, batch 64.
Weights: int32 magic 0x31324C50, d, C, P; int32 pairs[P][2]; float32 T[P][17][17][C]; float32 b[C]."""
import json, math, struct, sys

import numpy as np

NP_, LVL = 256, 17
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-5, 64, 40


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    X = np.minimum(X, LVL - 1)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # mutual information of each pair's joint value with the label (deterministic)
    Yc = np.bincount(y, minlength=C).astype(np.float64)
    py = (Yc + 1e-12) / n
    H_Y = -(py * np.log(py)).sum()
    mi = np.zeros(d * (d - 1) // 2)
    pairs_all = [(j, i) for j in range(d) for i in range(j + 1, d)]
    for pidx, (j, i) in enumerate(pairs_all):
        joint = X[:, j] * LVL + X[:, i]
        cnt = np.zeros(LVL * LVL, dtype=np.float64)
        np.add.at(cnt, joint, 1.0)
        pxy = cnt / n
        px = pxy.reshape(LVL, LVL).sum(axis=1, keepdims=True) + 1e-12
        pi = pxy.reshape(LVL, LVL).sum(axis=0, keepdims=True) + 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t = pxy * np.log(pxy / (px * pi)[:, :, None].reshape(-1) if False else 1.0)
        # compute MI directly from the LVLxLVL table
        M = pxy.reshape(LVL, LVL)
        outer = (M.sum(1)[:, None] * M.sum(0)[None, :]) + 1e-300
        with np.errstate(divide="ignore", invalid="ignore"):
            mi[pidx] = np.nansum(np.where(M > 0, M * np.log(M / outer), 0.0))
    order = np.lexsort((np.arange(len(mi)), -mi))[:NP_]
    P = len(order)
    PJ = np.array([pairs_all[k][0] for k in order], dtype=np.int32)
    PI = np.array([pairs_all[k][1] for k in order], dtype=np.int32)

    T = np.zeros((P, LVL * LVL, C), np.float32)   # pair tables
    b = np.zeros(C, np.float32)
    params = [T, b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    xj = X[:, PJ] * LVL + X[:, PI]                # n x P joint indices
    t = 0
    for _ in range(EPOCHS):
        rng = np.random.default_rng(SEED * 1000003 + t)
        for s in range(0, n, BATCH):
            idx = rng.permutation(n)[s:s + BATCH] if s == 0 else orderb[s:s + BATCH]
            yy = y[idx]
            S = T[:, xj[idx], :].sum(axis=0) + b          # B x C
            S = S - S.max(axis=1, keepdims=True)
            Pr = np.exp(S)
            Pr /= Pr.sum(axis=1, keepdims=True)
            Pr[np.arange(len(yy)), yy] -= 1.0
            g = (Pr / len(yy)).astype(np.float32)          # B x C
            gT = np.zeros_like(T)
            for p in range(P):
                np.add.at(gT[p], xj[idx, p], g)
            grads = [gT + L2 * T, g.sum(0)]
            t += 1
            for k2, (pp, gr) in enumerate(zip(params, grads)):
                m[k2] *= 0.9; m[k2] += 0.1 * gr
                v[k2] *= 0.999; v[k2] += 0.001 * gr * gr
                pp -= LR * (m[k2] / (1 - 0.9 ** t)) / (np.sqrt(v[k2] / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31324C50, d, C, P)
    out += np.stack([PJ, PI], axis=1).astype("<i4").tobytes()
    out += T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2: quadratic softmax as per-pair lookup tables. ./infer weights.bin in.rec N
 * Format: int32 magic 0x31324C50, d, C, P; int32 pairs[P][2]; float32 T[P][17][17][C]; float32 b[C].
 * Each input record is d bytes (values clamped to 0..16); output record is one byte, the argmax class. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31324C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], C = hd[2], P = hd[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || P < 0 ||
        nw != 16 + 8L * P + 4L * P * 17 * 17 * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *pj = hd + 4, *pi = pj + P;
    const float *T = (const float *)(pi + P), *b = T + (long)P * 17 * 17 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", it, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int p = 0; p < P; p++) {
            int j = pj[p], i2 = pi[p];
            if (j >= d || i2 >= d) { fprintf(stderr, "bad pair\n"); return 3; }
            int a = xi[j] < 17 ? xi[j] : 16, q = xi[i2] < 17 ? xi[i2] : 16;
            const float *t = T + (((long)p * 17 + a) * 17 + q) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```