```hypothesis
Family: label-handfeat — handcrafted time-series anomaly features + logistic regression.
A linear model on raw bytes (label-linear) must detect spikes, level shifts and frequency changes through
per-byte tables only; it cannot see temporal structure like first differences, deviation from a local median,
second differences or autocorrelation. I extract 12 fixed features per window (mean, std, range, mean/max/std
of first differences, max second difference, max deviation from running median-3, lag-1 autocorrelation,
count of |z|>2.5 outliers, max |z|, skew) and train a deterministic logistic head (Adam, fixed seed).
These features directly match the three injected anomaly types, so accuracy should clearly exceed
label-linear at a per-item cost of a few hundred ops (comparable or lower). If dev accuracy does not beat
label-linear, the anomalies are not captured by these statistics and the family fails.
```

```python
"""label-handfeat: handcrafted temporal anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (per 64-byte window, bytes mapped to values v=(b-127.5)*8/255): mean, std, range, mean|d1|,
max|d1|, std(d1), max|d2|, max|v - median3| (incl. endpoint vs neighbour), lag-1 autocorrelation,
count(|v-mean| > 2.5*std), max|v-mean|, skew. Features are z-scored with training stats; logistic head
trained full-batch with Adam (fixed iterations, no RNG use at all). Exported: int32 magic 0x31464148,
nf, C; float32 mu[nf], isd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x31464148


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    d = v.shape[1]
    m = v.mean(1, keepdims=True)
    s = v.std(1) + 1e-9
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    med = np.median(np.stack([v[:, :-2], v[:, 1:-1], v[:, 2:]], axis=0), axis=0)
    dev = np.abs(v[:, 1:-1] - med)
    ep = np.maximum(np.abs(v[:, 0] - v[:, 1]), np.abs(v[:, -1] - v[:, -2]))
    f = [m[:, 0], s, v.max(1) - v.min(1), np.abs(d1).mean(1), np.abs(d1).max(1),
         d1.std(1), np.abs(d2).max(1), np.maximum(dev.max(1), ep),
         ((v[:, :-1] - m) * (v[:, 1:] - m)).sum(1) / (d - 1) / s ** 2,
         (np.abs(v - m) > 2.5 * s[:, None]).sum(1).astype(np.float64),
         np.abs(v - m).max(1), ((v - m) ** 3).mean(1) / s ** 3]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, nf = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<4i", MAGIC, nf, 0, C)
           + mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat: ./infer weights.bin in.rec N — 12 handcrafted temporal features + linear head.
 * Weights: int32 magic 0x31464148, nf, unused, C; float32 mu[nf], isd[nf], W[nf][C], b[C].
 * Output: one byte per record, the argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *bi, int d, double *f) {
    double *v = malloc(d * sizeof(double));
    double *d1 = malloc((d > 1 ? d - 1 : 1) * sizeof(double));
    double *d2 = malloc((d > 2 ? d - 2 : 1) * sizeof(double));
    double tri[3], dev = 0.0, m = 0.0, s2 = 0.0, s3 = 0.0, cnt = 0.0;
    for (int j = 0; j < d; j++) { v[j] = ((double)bi[j] - 127.5) * (8.0 / 255.0); m += v[j]; }
    m /= d;
    for (int j = 0; j < d; j++) { double e = v[j] - m; s2 += e * e; s3 += e * e * e; }
    double sd = sqrt(s2 / d) + 1e-9;
    for (int j = 0; j < d - 1; j++) d1[j] = v[j + 1] - v[j];
    for (int j = 0; j < d - 2; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
    for (int j = 1; j < d - 1; j++) {
        tri[0] = v[j - 1]; tri[1] = v[j]; tri[2] = v[j + 1];
        qsort(tri, 3, sizeof(double), cmpd);
        double e = fabs(v[j] - tri[1]);
        if (e > dev) dev = e;
    }
    double ep = fabs(v[0] - v[1]) > fabs(v[d - 1] - v[d - 2]) ? fabs(v[0] - v[1]) : fabs(v[d - 1] - v[d - 2]);
    if (ep > dev) dev = ep;
    double mn = v[0], mx = v[0], a1 = 0.0, a4 = fabs(d1[0]), a5 = 0.0, a6 = fabs(d2[0]), cc = 0.0, a10 = 0.0;
    for (int j = 0; j < d; j++) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
    for (int j = 0; j < d - 1; j++) {
        a1 += fabs(d1[j]);
        if (fabs(d1[j]) > a4) a4 = fabs(d1[j]);
        a5 += d1[j] * d1[j];
    }
    a1 /= d - 1;
    a5 = sqrt(a5 / (d - 1) - a1 * a1) + 1e-9;
    for (int j = 0; j < d - 2; j++) if (fabs(d2[j]) > a6) a6 = fabs(d2[j]);
    for (int j = 0; j < d - 1; j++) cc += (v[j] - m) * (v[j + 1] - m);
    cc /= (d - 1) * sd * sd;
    for (int j = 0; j < d; j++) {
        double e = fabs(v[j] - m);
        if (e > 2.5 * sd) cnt += 1.0;
        if (e > a10) a10 = e;
    }
    f[0] = m; f[1] = sd; f[2] = mx - mn; f[3] = a1; f[4] = a4; f[5] = a5;
    f[6] = a6; f[7] = dev; f[8] = cc; f[9] = cnt; f[10] = a10; f[11] = (s3 / d) / (sd * sd * sd);
    free(v); free(d1); free(d2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464148) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[3];
    if (nf != NF || C < 1 || C > 256 || nw != 16 + 4L * nf * (2 + C) + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + nf;
    const float *W = isd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < nf; j++) t += (f[j] - (double)mu[j]) * (double)isd[j] * (double)W[(long)j * C + c];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    free(x); free(hd);
    return 0;
}
```