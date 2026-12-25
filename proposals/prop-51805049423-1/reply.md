```hypothesis
Family: label-featlog — engineered time-series anomaly features (mean, std, max |Δ|, max |Δ²|,
half-window level shift, roughness, range, Goertzel band energies at k=1..10, max residual vs a
5-tap moving average, robust spike stat max|Δ| − median|Δ|, std of Δ), z-scored, then a softmax
logistic head trained full-batch with Adam (deterministic, no RNG).
Why: the three injected anomaly types (spike, level shift, frequency change) are each almost
linearly separable in this feature space, while raw byte-table linear models must learn them
from 64 independent per-position weights and cannot shift-detect. Should beat label-linear
accuracy at much lower inference cost (O(d) float math vs O(64·256) table lookups).
Falsified if dev accuracy ≤ label-linear's or per-item cost is not lower.
```

```python
"""label-featlog: engineered anomaly features + softmax logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free full-batch Adam)
Features (double): 0 mean, 1 std, 2 max|d1|, 3 max|d2|, 4 |mean(first half)-mean(second half)|,
5 mean|d1|, 6 range, 7..7+G-1 log1p(Goertzel power at k=1..G), then max|x-MA5|, max|d1|-median|d1|, std(d1).
G = min(10, d//2). F = 10 + G. Weights file: int32 magic 0x46454131, G, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAGIC = 0x46454131
NF_K = 10
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    G = min(NF_K, d // 2)
    a1 = np.abs(np.diff(x, axis=1))
    a2 = np.abs(np.diff(x, 2, axis=1))
    mean = x.mean(1)
    std = x.std(1)
    m1 = x[:, :d // 2].mean(1)
    m2 = x[:, d // 2:].mean(1)
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    ma = sliding_window_view(pad, 5, axis=1).mean(-1)
    maxres = np.abs(x - ma).max(1)
    med1 = np.median(a1, axis=1)
    t = np.arange(d)
    P = []
    for k in range(1, G + 1):
        ang = 2.0 * np.pi * k * t / d
        A = x @ np.cos(ang)
        B = x @ np.sin(ang)
        P.append(np.log1p(A * A + B * B))
    F = [mean, std, a1.max(1), a2.max(1), np.abs(m1 - m2), a1.mean(1),
         x.max(1) - x.min(1)] + P + [maxres, a1.max(1) - med1, a1.std(1)]
    return np.column_stack(F), G


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fraw, G = features(X)
    Fdim = Fraw.shape[1]
    mu = Fraw.mean(0)
    sd = Fraw.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((Fraw - mu) / sd).astype(np.float64)
    n = len(y)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    wc = (n / (C * np.maximum(cnt, 1.0))) ** 0.5
    w = wc[y]
    wsum = w.sum()
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((Fdim, C))
    b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        Gw = (P - Y) * w[:, None]
        Gw /= wsum
        gW = Z.T @ Gw + L2 * W
        gb = Gw.sum(0)
        mw = 0.9 * mw + 0.1 * gW; vw = 0.999 * vw + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, G, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x46454131, G, C; float32 mu[F], sd[F], W[F][C], b[C]; F = 10 + G. */
#include <math.h>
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

static void features(const unsigned char *xi, int d, int G, double *f) {
    double mean = 0.0, m1 = 0.0, m2 = 0.0, mn = 1e30, mx = -1e30;
    double *a1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *a2 = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    for (int j = 0; j < d; j++) {
        double v = xi[j];
        mean += v;
        if (j < d / 2) m1 += v; else m2 += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    mean /= d; m1 /= d / 2; m2 /= (d - d / 2);
    double var = 0.0;
    for (int j = 0; j < d; j++) { double e = xi[j] - mean; var += e * e; }
    double std = sqrt(var / d);
    double maxa1 = 0.0, suma1 = 0.0, suma2 = 0.0, maxa2 = 0.0, va1 = 0.0;
    for (int j = 0; j + 1 < d; j++) {
        a1[j] = fabs((double)xi[j + 1] - xi[j]);
        if (a1[j] > maxa1) maxa1 = a1[j];
        suma1 += a1[j];
    }
    for (int j = 0; j + 2 < d; j++) {
        a2[j] = fabs(a1[j + 1] - a1[j]);
        if (a2[j] > maxa2) maxa2 = a2[j];
    }
    int n1 = d - 1;
    for (int j = 0; j < n1; j++) { double e = a1[j] - suma1 / n1; va1 += e * e; }
    /* median of |d1| (copy + insertion sort; n1 <= d-1, small) */
    double *tmp = malloc(sizeof(double) * (n1 > 0 ? n1 : 1));
    memcpy(tmp, a1, sizeof(double) * n1);
    for (int i = 1; i < n1; i++) { double v = tmp[i]; int j = i - 1; while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; } tmp[j + 1] = v; }
    double med1 = tmp[n1 / 2];
    /* max residual vs centered 5-tap moving average (edges clipped) */
    double maxres = 0.0;
    for (int j = 0; j < d; j++) {
        int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > d - 1 ? d - 1 : j + 2;
        double s = 0.0;
        for (int q = lo; q <= hi; q++) s += xi[q];
        s /= hi - lo + 1;
        double r = fabs(xi[j] - s);
        if (r > maxres) maxres = r;
    }
    f[0] = mean; f[1] = std; f[2] = maxa1; f[3] = maxa2; f[4] = fabs(m1 - m2);
    f[5] = suma1 / n1; f[6] = mx - mn;
    for (int k = 1; k <= G; k++) {
        double A = 0.0, B = 0.0;
        for (int j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * k * j / d;
            A += xi[j] * cos(ang);
            B += xi[j] * sin(ang);
        }
        f[6 + k] = log1p(A * A + B * B);
    }
    f[7 + G] = maxres; f[8 + G] = maxa1 - med1; f[9 + G] = sqrt(va1 / n1);
    free(a1); free(a2); free(tmp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "\x31\x45\x45\x46", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t G = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (G < 0 || G > 32 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long F = 10 + G;
    if (nw != 12 + 4L * (2 * F + F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F, *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8 || (int)k < 2 * (int)G || (int)k > 4096) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        features(xi, (int)k, (int)G, f);
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (long j = 0; j < F; j++) sc += ((f[j] - mu[j]) / sd[j]) * W[j * C + c];
            s[c] = sc;
            if (c > 0 && sc > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```