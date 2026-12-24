```hypothesis
Family: label-anofeat — a small hand-crafted feature set + L2 logistic regression, tuned for anomaly windows.
The three injected anomaly types each leave a simple scalar signature: spikes give a huge max |x - mean| and
max |second difference|; level shifts give large max deviation from a moving average and asymmetric half-window
mean |diff|; frequency changes change the half-window roughness ratio and diff sign-change count. A ~10-feature
linear model on these should separate the classes far better than 64 z-scored raw bytes (label-linear's view),
while inference is a single pass over 64 bytes — far cheaper per item than a 64*256-table dot product.
Failure evidence: dev accuracy at or below label-linear's (majority floor 0.895), i.e. the features do not capture
the injected anomaly types; then this family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (float64, computed identically in infer.c): mean, std, max|x-mean|, max|d1|, max|d2|,
mean|d1| first half, mean|d1| second half, log roughness ratio (mean|d2| halves), diff sign changes,
max deviation from centered moving average (width 9).
Weights: int32 magic 0x41464C31, nfeat F, 0, 0; then float64 mean[F], std[F], w[F], b."""
import json, struct, sys
import numpy as np

SEED = 1
EPOCHS, LR, L2 = 400, 0.05, 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def feats(X):
    X = X.astype(np.float64)
    v = X * 8.0 / 255.0 - 4.0
    n = v.shape[0]
    mean = v.mean(axis=1)
    dev = v - mean[:, None]
    std = np.sqrt((dev * dev).mean(axis=1))
    mx = np.abs(dev).max(axis=1)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    mxd1 = np.abs(d1).max(axis=1)
    mxd2 = np.abs(d2).max(axis=1)
    h1 = np.abs(d1[:, :31]).mean(axis=1)
    h2 = np.abs(d1[:, 32:]).mean(axis=1)
    r1 = np.abs(d2[:, :30]).mean(axis=1)
    r2 = np.abs(d2[:, 31:]).mean(axis=1)
    ratio = np.log((r1 + 1e-3) / (r2 + 1e-3))
    sc = (d1[:, 1:] * d1[:, :-1] < 0).sum(axis=1).astype(np.float64)
    ker = np.ones(9) / 9.0
    ma = np.empty_like(v)
    for i in range(64):
        lo, hi = max(0, i - 4), min(64, i + 5)
        ma[:, i] = v[:, lo:hi].mean(axis=1)
    mav = np.abs(v - ma).max(axis=1)
    F = np.column_stack([mean, std, mx, mxd1, mxd2, h1, h2, ratio, sc, mav])
    assert F.shape[0] == n and F.shape[1] == 10 and np.all(np.isfinite(F))
    return F

def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, f = Z.shape
    Z = np.column_stack([Z, np.ones(n)])
    w = np.zeros(f + 1)
    m = np.zeros(f + 1); s2 = np.zeros(f + 1)
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / n
        g[:f] += L2 * w[:f]
        m = 0.9 * m + 0.1 * g
        s2 = 0.999 * s2 + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s2 / (1 - 0.999 ** t)) + 1e-8)
    wb, b = w[:f], w[f]
    out = struct.pack("<4i", 0x41464C31, f, 0, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += wb.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features must match train.py's feats() exactly (float64). Output: one byte, 1 if p > 0.5. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

#define NF 10

static void features(const unsigned char *xi, double *F) {
    double v[D], d1[D - 1], d2[D - 2], sum = 0.0;
    for (int i = 0; i < D; i++) { v[i] = xi[i] * 8.0 / 255.0 - 4.0; sum += v[i]; }
    double mean = sum / D, dev[D], ss = 0.0, mx = 0.0;
    for (int i = 0; i < D; i++) {
        dev[i] = v[i] - mean;
        ss += dev[i] * dev[i];
        double a = fabs(dev[i]);
        if (a > mx) mx = a;
    }
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double mxd1 = 0, mxd2 = 0, h1 = 0, h2 = 0, r1 = 0, r2 = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(d1[i]);
        if (a > mxd1) mxd1 = a;
        if (i < 31) h1 += a; else h2 += a;
    }
    h1 /= 31.0; h2 /= 32.0;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(d2[i]);
        if (a > mxd2) mxd2 = a;
        if (i < 30) r1 += a; else r2 += a;
    }
    r1 /= 30.0; r2 /= 32.0;
    double ratio = log((r1 + 1e-3) / (r2 + 1e-3));
    double sc = 0;
    for (int i = 0; i < D - 2; i++) if (d1[i + 1] * d1[i] < 0) sc += 1.0;
    double mav = 0;
    for (int i = 0; i < D; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > D ? D : i + 5, c = hi - lo;
        double s = 0;
        for (int j = lo; j < hi; j++) s += v[j];
        double a = fabs(v[i] - s / c);
        if (a > mav) mav = a;
    }
    F[0] = mean; F[1] = sqrt(ss / D); F[2] = mx; F[3] = mxd1; F[4] = mxd2;
    F[5] = h1; F[6] = h2; F[7] = ratio; F[8] = sc; F[9] = mav;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "AFL1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t f;
    memcpy(&f, wb + 4, 4);
    if (f != NF || nw != 16 + 8L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + NF,
                 *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF], z = *bp;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, F);
        pos += 4 + k;
        double a = *bp;
        for (int j = 0; j < NF; j++) a += w[j] * ((F[j] - mu[j]) / sd[j]);
        unsigned char out = a > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    (void)z;
    return 0;
}
```