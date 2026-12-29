```hypothesis
Family: label-anofe — hand-crafted anomaly features + logistic regression.
The card says anomalies are exactly one of: single spike (+-8 sd), level shift (+6 sd), or frequency
change. Instead of learning a linear map over 64 raw bytes (label-linear), I compute a small vector of
statistically targeted features per window (robust peak z-score, max/mean first and second differences,
half-window mean gap for level shifts, zero-crossing rate and high-frequency residual energy for frequency
changes, tail-mass fraction), then train a plain logistic layer on them. The features are the detectors an
engineer would write for these three injection types, so a linear head over them should separate the
classes with far fewer effective parameters than 64*2 byte tables, generalising better from 4000 windows,
and inference is ~15 float ops per sample instead of 64 table lookups. Result showing it does not work:
dev accuracy at or below label-linear's (i.e. no gain over a raw-byte linear model), which would mean the
anomalies are separable only through interactions the feature set misses.
```

```python
"""label-anofe: targeted anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window (bytes decoded as v = b/255*8 - 4): robust peak z, max|d1|, mean|d1|,
half-mean gap, zero crossings, std(d2), max|d2|, hf-residual std, top-k mean z, tail fraction.
Logistic regression, full-batch Adam, deterministic. Weights file: magic "ANF1", K, C, then
float32 mu[K], sd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR = 1, 4000, 0.05
MAGIC = 0x31464E41  # "ANF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = v.shape
    med = np.median(v, axis=1, keepdims=True)
    mad = np.median(np.abs(v - med), axis=1, keepdims=True)
    sd = 1.4826 * mad
    sd = np.where(sd < 1e-6, v.std(axis=1, keepdims=True) + 1e-6, sd)
    z = (v - med) / sd
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    hf = v - np.convolve(np.eye(d), np.ones(5) / 5.0)[::1, :][:, :d] @ v.T  # placeholder, replaced below
    # moving average (edge-padded), vectorised deterministically
    ker = np.ones(5) / 5.0
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    ma = np.empty_like(v)
    for s in range(5):
        ma += pad[:, s:s + d] * ker[s]
    hf = v - ma
    s1 = v.std(axis=1, keepdims=True) + 1e-6
    zm = v - v.mean(axis=1, keepdims=True)
    zc = (np.diff(np.signbit(zm), axis=1) != 0).sum(axis=1, keepdims=True).astype(np.float64)
    topk = np.sort(np.abs(z), axis=1)[:, -4:].mean(axis=1, keepdims=True)
    tail = (np.abs(z) > 3.0).mean(axis=1, keepdims=True)
    F = np.concatenate([
        np.abs(z).max(axis=1, keepdims=True),
        np.abs(d1).max(axis=1, keepdims=True),
        np.abs(d1).mean(axis=1, keepdims=True),
        np.abs(v[:, d // 2:].mean(axis=1, keepdims=True) - v[:, :d // 2].mean(axis=1, keepdims=True)),
        zc.astype(np.float64),
        d2.std(axis=1, keepdims=True),
        np.abs(d2).max(axis=1, keepdims=True),
        hf.std(axis=1, keepdims=True) / s1,
        topk,
        tail,
        np.abs(z).mean(axis=1, keepdims=True),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float64)
    n, K = Z.shape
    W = np.zeros((K, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    rng = np.random.default_rng(SEED)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW, gb = Z.T @ G, G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, K, 0, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofe infer: ./infer weights.bin in.rec N
 * Recomputes the targeted anomaly features from each 64-byte window and applies the trained
 * logistic head. Weights file: int32 magic 0x31464E41, K, 0, C; float32 mu[K], sd[K], W[K][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define K 11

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

static int cmp_f64(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4]; memcpy(hd, wb, 16);
    int Kf = hd[1], C = hd[3];
    if (Kf != K || C != 2 || nw != (long)(16 + 4 * (K + K + K * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + K;
    const float *W = sd + K, *B = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], zs[D], zabs[D], mad_buf[D], ma[D], d1[D - 1], d2[D - 2], F[K];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= D;
        /* median / MAD via sort of a copy */
        for (int j = 0; j < D; j++) mad_buf[j] = v[j];
        qsort(mad_buf, D, sizeof(double), cmp_f64);
        double med = 0.5 * (mad_buf[31] + mad_buf[32]);
        for (int j = 0; j < D; j++) mad_buf[j] = v[j] - med;
        qsort(mad_buf, D, sizeof(double), cmp_f64);
        double mad = 0.5 * (mad_buf[31] + mad_buf[32]);
        double srob = 1.4826 * mad;
        double sstd = 0.0;
        for (int j = 0; j < D; j++) { double e = v[j] - mean; sstd += e * e; }
        sstd = sstd / D; sstd = sstd > 0 ? sstd : 0.0;
        /* sqrt */
        double r = sstd > 0 ? sstd : 1e-12, g = r; for (int it = 0; it < 40; it++) { g = 0.5 * (g + r / g); }
        sstd = g;
        if (srob < 1e-6) srob = sstd + 1e-6;
        double maxz = 0.0, sumz = 0.0, tail = 0.0, top4[4] = {0, 0, 0, 0};
        int zc = 0, prevsign = 0;
        for (int j = 0; j < D; j++) {
            zs[j] = (v[j] - med) / srob; zabs[j] = zs[j] > 0 ? zs[j] : -zs[j];
            if (zabs[j] > maxz) maxz = zabs[j];
            sumz += zabs[j];
            if (zabs[j] > 3.0) tail += 1.0;
            int sg = v[j] >= mean ? 1 : 0;
            if (j > 0 && sg != prevsign) zc++;
            prevsign = sg;
            /* moving average with edge padding */
            int a = j - 2 < 0 ? 0 : j - 2, b2 = j + 2 > D - 1 ? D - 1 : j + 2;
            double s = 0.0; for (int t2 = a; t2 <= b2; t2++) s += v[t2];
            ma[j] = s / (double)(b2 - a + 1);
        }
        for (int j = 0; j < D - 1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
        double maxa1 = 0.0, suma1 = 0.0;
        for (int j = 0; j < D - 1; j++) { double a = d1[j] > 0 ? d1[j] : -d1[j]; if (a > maxa1) maxa1 = a; suma1 += a; }
        double d2m = 0.0, d2s = 0.0, maxa2 = 0.0;
        for (int j = 0; j < D - 2; j++) d2m += d2[j];
        d2m /= (D - 2);
        for (int j = 0; j < D - 2; j++) { double e = d2[j] - d2m; d2s += e * e; double a = d2[j] > 0 ? d2[j] : -d2[j]; if (a > maxa2) maxa2 = a; }
        d2s /= (D - 2);
        { double r2 = d2s > 0 ? d2s : 0.0, g2 = r2 > 0 ? r2 : 1e-12; for (int it = 0; it < 40; it++) g2 = 0.5 * (g2 + (r2 > 0 ? r2 : 1e-12) / g2); d2s = g2; }
        double hfs = 0.0;
        for (int j = 0; j < D; j++) { double e = v[j] - ma[j]; hfs += e * e; }
        hfs /= D;
        { double g3 = hfs > 0 ? hfs : 1e-12; for (int it = 0; it < 40; it++) g3 = 0.5 * (g3 + (hfs > 0 ? hfs : 1e-12) / g3); hfs = g3; }
        /* top-4 mean of zabs (selection, deterministic) */
        for (int j = 0; j < D; j++)
            for (int q = 0; q < 4; q++)
                if (zabs[j] > top4[q]) { double tmp = top4[q]; top4[q] = zabs[j]; zabs[j] = tmp; }
        double topk = 0.25 * (top4[0] + top4[1] + top4[2] + top4[3]);
        double half = 0.0;
        { double l = 0.0, rr = 0.0; for (int j = 0; j < 32; j++) { l += v[j]; rr += v[j + 32]; } half = l / 32.0 - rr / 32.0; if (half < 0) half = -half; }
        F[0] = maxz; F[1] = maxa1; F[2] = suma1 / (D - 1); F[3] = half; F[4] = (double)zc;
        F[5] = d2s; F[6] = maxa2; F[7] = hfs / sstd; F[8] = topk; F[9] = tail / D; F[10] = sumz / D;
        double sc[2];
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int j = 0; j < K; j++) {
                double z = (F[j] - (double)mu[j]) / ((double)sd[j] > 1e-9 ? (double)sd[j] : 1e-9);
                s += z * (double)W[j * C + c];
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```