```hypothesis
Family: label-featlog — handcrafted time-series anomaly features (demeaned samples, z-scored samples, first
differences, plus 8 scalars: sd, max|z|, max |second difference|, tail-minus-head mean shift, log energy ratio
between window halves, mean, range, lag-1 autocorrelation) fed to a multinomial logistic regression trained with
Adam and class weighting. Why: the three anomaly types (spike, level shift, frequency change) are each directly
exposed by one of these features, while raw-byte linear models must waste capacity recovering local differencing
structure; features are also cheap (O(d) per item), so infer cost stays near label-linear. Hyperparameter (class
weight, which sets the majority/anomaly trade-off) is picked on the card's tuning split only. Failure mode: if
dev accuracy <= label-linear's (~0.90 majority floor with no gain), the features are not separating the injected
anomalies and the family should be dropped.
```

```python
"""label-featlog: handcrafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single thread)
Features per 64-byte window (decoded x = b/255*8-4): demeaned x (d), z-scored x (d), first diffs (d),
scalars [sd, max|z|, max|2nd diff|, mean(z[last eighth])-mean(z[first eighth]),
log(sum diff^2 first half / second half), mean, max-min, lag-1 autocorr]. Columns standardized with training
stats (folded into exported weights). Class weight and L2 chosen on the tuning split (last 20% of train.in,
file order), then retrained on all of train. Weights: int32 magic 0x46455831, d, C, D; float32 W[D][C], b[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR = 1, 3000, 0.05
CW_GRID = (1.0, 2.0, 3.0, 4.0, 6.0)
L2_GRID = (1e-4, 1e-3)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    X = B.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = X.shape
    mu = X.mean(1, keepdims=True)
    sd = X.std(1, keepdims=True) + 1e-12
    Z = (X - mu) / sd
    D = np.empty_like(X)
    D[:, :-1] = X[:, 1:] - X[:, :-1]
    D[:, -1] = X[:, -1] - X[:, -2]
    h = d // 8
    maxz = np.abs(Z).max(1)
    s2 = Z[:, 2:] - 2 * Z[:, 1:-1] + Z[:, :-2]
    max2 = np.abs(s2).max(1)
    shift = Z[:, d - h:].mean(1) - Z[:, :h].mean(1)
    e1 = (D[:, : d // 2] ** 2).sum(1)
    e2 = (D[:, d // 2:] ** 2).sum(1)
    lr = np.log((e1 + 1e-9) / (e2 + 1e-9))
    rng_ = X.max(1) - X.min(1)
    lag1 = (Z[:, :-1] * Z[:, 1:]).sum(1) / (d - 1)
    S = np.stack([sd[:, 0], maxz, max2, shift, lr, mu[:, 0], rng_, lag1], 1)
    return np.concatenate([X - mu, Z, D, S], 1)


def train_logit(F, y, cw, l2, seed):
    n, dim = F.shape
    C = 2
    rng = np.random.default_rng(seed)
    W = (rng.uniform(-1, 1, (dim, C)) * 1e-3).astype(np.float64)
    b = np.zeros(C)
    wts = np.where(y == 1, cw, 1.0)
    wts = wts / wts.sum()
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros(C); vb = np.zeros(C)
    for t in range(1, ITERS + 1):
        s = F @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Y) * wts[:, None]
        gW = F.T @ G + l2 * W
        gb = G.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = features(X)
    dim = F.shape[1]
    cut = n - n // 5  # tuning split: last 20%, file order
    Ftr, ytr = F[:cut], y[:cut]
    fmu, fsd = Ftr.mean(0), Ftr.std(0)
    fsd = np.where(fsd < 1e-12, 1.0, fsd)
    Ztr = (Ftr - fmu) / fsd
    Ztu = (F[cut:] - fmu) / fsd
    ytu = y[cut:]
    best, best_acc = None, -1.0
    for l2 in L2_GRID:
        for cw in CW_GRID:
            W, b = train_logit(Ztr, ytr, cw, l2, SEED)
            pred = (Ztu @ W + b).argmax(1)
            acc = float((pred == ytu).mean())
            if acc > best_acc:
                best_acc, best = (cw, l2), acc
    cw, l2 = best
    W, b = train_logit((F - fmu) / fsd, y, cw, l2, SEED)
    Wf = W / fsd[:, None]
    bf = b - (fmu / fsd) @ W
    out = struct.pack("<4i", 0x46455831, d, card["classes"], dim)
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Header: int32 magic 0x46455831, d (bytes/item), C (classes), D (features); float32 W[D][C], b[C].
 * Features (double, mirrors train.py): decoded x=b/255*8-4; demeaned x, z-scored x, first diffs (d each),
 * scalars [sd, max|z|, max|2nd diff|, tail-head mean shift, log diff-energy half ratio, mean, range, lag-1].
 * Output: one byte per record, argmax class (first max wins). */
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

static void features(const unsigned char *rec, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double *z = malloc(sizeof(double) * d);
    double mu = 0.0;
    for (int i = 0; i < d; i++) { x[i] = rec[i] / 255.0 * 8.0 - 4.0; mu += x[i]; }
    mu /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = x[i] - mu; var += e * e; }
    double sd = sqrt(var / d) + 1e-12;
    double maxz = 0.0, max2 = 0.0, lag1 = 0.0;
    for (int i = 0; i < d; i++) {
        z[i] = (x[i] - mu) / sd;
        if (fabs(z[i]) > maxz) maxz = fabs(z[i]);
    }
    for (int i = 1; i + 1 < d; i++) {
        double s = z[i + 1] - 2.0 * z[i] + z[i - 1];
        if (fabs(s) > max2) max2 = fabs(s);
    }
    for (int i = 0; i + 1 < d; i++) lag1 += z[i] * z[i + 1];
    lag1 /= (d - 1);
    int h = d / 8, half = d / 2;
    double sh = 0.0, e1 = 0.0, e2 = 0.0, mn = x[0], mx = x[0];
    for (int i = d - h; i < d; i++) sh += z[i];
    for (int i = 0; i < h; i++) sh -= z[i];
    sh /= h;
    for (int i = 0; i < half - 1; i++) { double dd = x[i + 1] - x[i]; e1 += dd * dd; }
    for (int i = half; i + 1 < d; i++) { double dd = x[i + 1] - x[i]; e2 += dd * dd; }
    for (int i = 0; i < d; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    int o = 0;
    for (int i = 0; i < d; i++) f[o++] = x[i] - mu;
    for (int i = 0; i < d; i++) f[o++] = z[i];
    for (int i = 0; i < d; i++) f[o++] = (i + 1 < d) ? x[i + 1] - x[i] : x[d - 1] - x[d - 2];
    f[o++] = sd; f[o++] = maxz; f[o++] = max2; f[o++] = sh;
    f[o++] = log((e1 + 1e-9) / (e2 + 1e-9));
    f[o++] = mu; f[o++] = mx - mn; f[o++] = lag1;
    free(x); free(z);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455831) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d < 8 || d > (1 << 20) || C < 1 || C > 256 || D < 8 ||
        nw != 16 + 4L * ((long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * D);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < D; j++) {
            double fj = f[j];
            for (int c = 0; c < C; c++) s[c] += fj * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```