```hypothesis
Family: label-resfeat-lin — robust time-series residual features + linear classifier.
Anomaly types here (spike, level shift, frequency change) are exactly captured by cheap window statistics:
half-mean difference (level shift), max deviation from the median and max second difference (spike),
and first/second-half high-frequency energy via mean |second difference| (frequency change). A linear
model on ~14 such handcrafted features should separate the 10% anomalous windows far better than the
per-byte table family (label-linear), which must learn time-position-specific weights from only 4000
examples. Cost per item is tiny (one pass over 64 bytes). Failure mode: if the injected anomalies are
not separable by these statistics (e.g. subtle phase shifts), dev accuracy will fall to the majority
floor (~89.5%); then this family does not help.
```

```python
"""label-resfeat-lin: robust window statistics + linear logistic classifier for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (computed on decoded samples v = b*8/255 - 4): mean, std, range, half means, half-mean gap,
median, max |v-median|, mean/max |first difference|, mean/max |second difference| (whole, first half, second half).
Weights format: int32 magic 0x52464C31, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F = 14
MAGIC = 0x52464C31
LR, L2, ITERS = 0.5, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    # v: float64 array length >= 4
    n = len(v)
    h = n // 2
    med = np.median(v)
    d1 = np.abs(np.diff(v))
    d2 = np.abs(v[2:] - 2 * v[1:-1] + v[:-2])
    m2a = d2[:h].mean() if h else 0.0
    m2b = d2[h:].mean() if h else 0.0
    return np.array([
        v.mean(), v.std(), v.max() - v.min(),
        v[:h].mean(), v[h:].mean(), v[h:].mean() - v[:h].mean(),
        med, np.abs(v - med).max(),
        d1.mean(), d1.max(),
        d2.mean(), d2.max(), m2a, m2b,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    V = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(V)

    Xf = np.stack([features(V[i]) for i in range(n)])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Xf - mu) / sd).astype(np.float64)

    W = np.zeros((F, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    for _ in range(ITERS):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        W -= LR * (Z.T @ G + L2 * W)
        b -= LR * G.sum(axis=0)

    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat-lin inference: ./infer weights.bin in.rec N
 * Features must match train.py exactly. Weights: int32 magic 0x52464C31, F, C;
 * float32 mu[F], sd[F], W[F*C], b[C]. Output: one byte per record (argmax class, first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FMAX 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int n, double *f) {
    double v[FMAX];
    for (int i = 0; i < n && i < FMAX; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    if (n > FMAX) n = FMAX;
    int h = n / 2;
    double mean = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < n; i++) { mean += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    mean /= n;
    double var = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < n; i++) m2 += v[i];
    m1 /= h ? h : 1; m2 /= (n - h) ? (n - h) : 1;
    for (int i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= n;
    double med;
    double s[FMAX];
    memcpy(s, v, sizeof(double) * n);
    qsort(s, n, sizeof(double), cmpd);
    med = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    double dmax = 0;
    for (int i = 0; i < n; i++) { double a = v[i] - med; a = a < 0 ? -a : a; if (a > dmax) dmax = a; }
    double d1m = 0, d1x = 0;
    for (int i = 0; i + 1 < n; i++) {
        double a = v[i + 1] - v[i]; a = a < 0 ? -a : a;
        d1m += a; if (a > d1x) d1x = a;
    }
    int nd1 = n - 1; d1m /= nd1 ? nd1 : 1;
    double d2m = 0, d2x = 0, d2a = 0, d2b = 0;
    for (int i = 0; i + 2 < n; i++) {
        double a = v[i + 2] - 2 * v[i + 1] + v[i]; a = a < 0 ? -a : a;
        d2m += a; if (a > d2x) d2x = a;
        if (i < h) d2a += a; else d2b += a;
    }
    int nd2 = n - 2; d2m /= nd2 ? nd2 : 1;
    d2a /= h ? h : 1; d2b /= (nd2 - h) ? (nd2 - h) : 1;
    f[0] = mean; f[1] = var; f[2] = mx - mn;
    f[3] = m1; f[4] = m2; f[5] = m2 - m1;
    f[6] = med; f[7] = dmax;
    f[8] = d1m; f[9] = d1x;
    f[10] = d2m; f[11] = d2x; f[12] = d2a; f[13] = d2b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x4C || wb[2] != 0x46 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F < 1 || F > FMAX || C < 1 || C > 256 ||
        nw != 12 + 4L * (2 * (long)F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[FMAX];
    double sc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 4) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```