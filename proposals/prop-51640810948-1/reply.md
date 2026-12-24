```hypothesis
Family: label-featlog — a fixed, interpretable feature extractor for 64-sample windows (half-mean difference for level shifts, max second difference and max |z| for spikes, diff-energy/variance ratio and zero-crossing count for frequency changes, plus smoothness residual, skew, kurtosis, half-std ratio), followed by a standardized multinomial logistic head trained with deterministic full-batch Adam in numpy.

Why it should do well: the three anomaly types in the card are defined by exactly these statistics, while label-linear only sees per-byte tables with no cross-sample interactions, so it cannot directly express "mean of half 1 minus half 2" or "max second difference". Features should separate the 10% anomalous windows with far fewer parameters and near-zero inference cost (a dozen float ops per feature), beating label-linear on dev accuracy and costing far fewer instructions/ns per item.

What would show it does not: if dev accuracy is <= label-linear's, or if the hand features fail to react to the injected anomalies (e.g. anomalies are subtler than scale-2 sd suggests), the family is falsified and should be dropped.
```

```python
"""label-featlog: hand-crafted window statistics + standardized multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless full-batch Adam)
Features (all computed on x = b/255*8-4): half-mean diff, last-8 mean vs overall, max |2nd diff|,
mean |1st diff|, std, max|z|, diff-energy/var ratio, zero crossings of centered signal, skew, kurtosis,
second-half/first-half std ratio, max |x - 5-sample rolling mean|.
Weights: int32 magic 0x31525446, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

LR, L2, STEPS = 0.05, 1e-4, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = X.shape
    h = d // 2
    m = X.mean(1, keepdims=True)
    Xc = X - m
    sd = X.std(1) + 1e-9
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    s1 = X[:, :h].std(1) + 1e-9
    s2 = X[:, h:].std(1) + 1e-9
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), X], axis=1), axis=1)
    loc = (cs[:, 5:] - cs[:, :-5]) / 5.0
    z = Xc / sd[:, None]
    zc = np.diff(np.signbit(Xc).astype(np.int8), axis=1).sum(1).astype(np.float64)
    return np.stack([
        X[:, :h].mean(1) - X[:, h:].mean(1),
        X[:, -8:].mean(1) - m[:, 0],
        np.abs(d2).max(1),
        np.abs(d1).mean(1),
        sd,
        np.abs(Xc).max(1) / sd,
        (d1 ** 2).mean(1) / (sd ** 2 + 1e-9),
        zc,
        (z ** 3).mean(1),
        (z ** 4).mean(1),
        s2 / s1,
        np.abs(X[:, 2:-2] - loc).max(1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(Xb)
    mu, sg = F.mean(0), F.std(0) + 1e-9
    Z = ((F - mu) / sg).astype(np.float64)
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    for _ in range(STEPS):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        gW = Z.T @ P / n + L2 * W
        gb = P.sum(0) / n
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<3i", 0x31525446, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N — computes the same 12 window features as train.py
 * (in double), standardizes with stored mu/sd, argmax of the linear head. Output: 1 byte per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 12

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
    int32_t hd[3];
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 12);
    if (hd[0] != 0x31525446) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sg = mu + F;
    const float *W = sg + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 16) { fprintf(stderr, "item %ld too short (%u bytes)\n", i, k); return 3; }
        double *X = malloc(sizeof(double) * d);
        double *d1 = malloc(sizeof(double) * (d - 1));
        double *cs = malloc(sizeof(double) * (d + 1));
        double sum = 0.0;
        for (int j = 0; j < d; j++) { X[j] = xi[j] / 255.0 * 8.0 - 4.0; sum += X[j]; }
        double m = sum / d;
        int h = d / 2;
        double s1h = 0, s2h = 0;
        for (int j = 0; j < h; j++) s1h += X[j];
        for (int j = h; j < d; j++) s2h += X[j];
        double mean1 = s1h / h, mean2 = s2h / (d - h);
        double last8 = 0; for (int j = d - 8 > 0 ? d - 8 : 0; j < d; j++) last8 += X[j];
        last8 /= d - (d - 8 > 0 ? d - 8 : 0);
        double v = 0, sk = 0, ku = 0, s1v = 0, s2v = 0;
        for (int j = 0; j < d; j++) {
            double z = X[j] - m; v += z * z; double zz = z * z; sk += zz * z; ku += zz * zz;
            if (j < h) s1v += z * z; else s2v += z * z;
        }
        double sd = sqrt(v / d) + 1e-9;
        double mad2 = 0, mad1 = 0, ed1 = 0, maxz = 0, mroll = 0, zc = 0;
        for (int j = 0; j + 1 < d; j++) {
            d1[j] = X[j + 1] - X[j];
            mad1 += fabs(d1[j]); ed1 += d1[j] * d1[j];
            if (j + 2 < d) { double dd = X[j + 2] - 2 * X[j + 1] + X[j]; if (fabs(dd) > mad2) mad2 = fabs(dd); }
        }
        mad1 /= d - 1;
        for (int j = 0; j < d; j++) {
            double z = (X[j] - m) / sd;
            if (fabs(z) > maxz) maxz = fabs(z);
        }
        for (int j = 0; j + 1 < d; j++)
            if (((X[j] - m) >= 0) != ((X[j + 1] - m) >= 0)) zc += 1;
        cs[0] = 0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + X[j];
        for (int j = 0; j + 5 <= d; j++) {
            double lm = (cs[j + 5] - cs[j]) / 5.0;
            double r = fabs(X[j + 2] - lm);
            if (r > mroll) mroll = r;
        }
        double fs[NF] = {
            mean1 - mean2, last8 - m, mad2, mad1, sd, maxz,
            ed1 / (d - 1) / (sd * sd + 1e-9), zc,
            sk / d / (sd * sd * sd + 1e-18), ku / d,
            (sqrt(s2v / (d - h)) + 1e-9) / (sqrt(s1v / h) + 1e-9), mroll
        };
        double sc[256], best;
        int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += ((fs[j] - (double)mu[j]) / (double)sg[j]) * W[(long)j * C + c];
            sc[c] = s;
            if (c == 0 || s > best) { best = s; bc = c; }
        }
        unsigned char out = (unsigned char)bc;
        put_rec(stdout, &out, 1);
        free(X); free(d1); free(cs);
    }
    free(wb);
    return 0;
}
```