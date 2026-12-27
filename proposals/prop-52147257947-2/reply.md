```hypothesis
Family: "label-resfeat" — a feature-space linear classifier using hand-crafted signal descriptors of the
64-sample window: mean, std, first/second difference magnitudes, half-window mean shift, and
std-normalized excursion and roughness ratios. Spikes give huge |d2| and excursion, level shifts give
a large half-mean difference and a d2 outlier at the step, frequency changes raise |d1| roughness
relative to amplitude. A z-scored logistic layer on ~11 such features should separate the 10% anomalous
windows far better than a per-byte linear table, which must learn temporal structure from raw lookups.
If dev accuracy does not beat label-linear (or cost per item is not comparable), the hypothesis fails —
e.g. if quantization noise makes the descriptors uninformative. Cost should be very low: O(d) per item,
no tables of size 256*d.
```

```python
"""Feature-space logistic family for fixed-length ordinal label tasks (label-resfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed)
Features per 64-byte window: mean, std, max|d1|, mean|d1|, max|d2|, mean|d2|, |mean(first half) -
mean(second half)|, (max-mean)/std, (mean-min)/std, mean|d1|/(std+e), mean|d2|/(std+e).
Z-scored by training stats; multinomial logistic, full-batch GD, L2. No randomness needed.
Weights: int32 magic 0x52455331, nF, C; float32 mu[nF], sd[nF], W[nF*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
LR, ITERS, L2 = 0.2, 4000, 1e-3
EPS = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + EPS
    d1 = np.abs(np.diff(X, axis=1))
    d2 = np.abs(np.diff(X, n=2, axis=1))
    half = X.shape[1] // 2
    f = np.concatenate([
        mu,
        sd,
        d1.max(axis=1, keepdims=True),
        d1.mean(axis=1, keepdims=True),
        d2.max(axis=1, keepdims=True),
        d2.mean(axis=1, keepdims=True),
        np.abs(X[:, :half].mean(axis=1, keepdims=True) - X[:, half:].mean(axis=1, keepdims=True)),
        (X.max(axis=1, keepdims=True) - mu) / sd,
        (mu - X.min(axis=1, keepdims=True)) / sd,
        (d1.mean(axis=1, keepdims=True)) / sd,
        (d2.mean(axis=1, keepdims=True)) / sd,
    ], axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n, nF = F.shape
    mu, sd = F.mean(axis=0), F.std(axis=0) + EPS
    Z = (F - mu) / sd
    W = np.zeros((nF, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    for _ in range(ITERS):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<3i", MAGIC, nF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature logistic family: ./infer weights.bin in.rec N
 * Weight file: int32 magic 0x52455331, nF, C; float32 mu[nF], sd[nF], W[nF*C], b[C].
 * Each input record must be 64 bytes; output is one byte, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define D 64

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

static void features(const unsigned char *x, float *f, const float *mu, const float *sd) {
    double m = 0, m2 = 0;
    for (int i = 0; i < D; i++) m += x[i];
    m /= D;
    for (int i = 0; i < D; i++) { double e = x[i] - m; m2 += e * e; }
    double s = sqrt(m2 / D) + 1e-6;
    double d1max = 0, d1sum = 0, d2max = 0, d2sum = 0, xmax = x[0], xmin = x[0], h1 = 0, h2 = 0;
    int half = D / 2;
    for (int i = 0; i < D; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
        if (i < half) h1 += x[i]; else h2 += x[i];
    }
    h1 /= half; h2 /= D - half;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs((double)x[i + 1] - x[i]);
        if (a > d1max) d1max = a;
        d1sum += a;
        if (i < D - 2) {
            double b = fabs((double)x[i + 2] - 2.0 * x[i + 1] + x[i]);
            if (b > d2max) d2max = b;
            d2sum += b;
        }
    }
    double v[NF] = {m, s, d1max, d1sum / (D - 1), d2max, d2sum / (D - 2), fabs(h1 - h2),
                    (xmax - m) / s, (m - xmin) / s, (d1sum / (D - 1)) / s, (d2sum / (D - 2)) / s};
    for (int i = 0; i < NF; i++) f[i] = (float)((v[i] - mu[i]) / sd[i]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "RES", 3) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nF, C;
    memcpy(&magic, wb, 4); memcpy(&nF, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x52455331 || nF != NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * nF + (long)nF * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + nF;
    const float *W = sd + nF, *b = W + (long)nF * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[NF], sc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f, mu, sd);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)f[j] * W[(long)j * C + c];
            sc[c] = (float)s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```