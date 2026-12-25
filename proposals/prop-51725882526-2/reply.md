```hypothesis
Family: label-resid — a hand-crafted residual-feature logistic scorer for anomaly windows.
Idea: all three injected anomaly types (spike, level shift, frequency change) break the local
smoothness of a noisy sinusoid. A running median-of-5 smoother removes the smooth signal and much
noise; simple statistics of the residual (max, mean, half-window mean shift, max residual jump,
max second difference), each normalized by the window's own std, separate anomalous windows from
normal ones almost linearly. Train.py fits an L2 logistic regression on these 5 features with
deterministic full-batch gradient descent, and tunes the decision threshold on the card's tuning
split (last 20% of train.in); weights.bin stores feature mu/sd, weights, bias and threshold.
infer.c recomputes the identical features in double precision and applies the threshold — no
per-byte tables, so inference is a few hundred ns/item, far below table/MLP families.
It should beat label-linear because the informative geometry is engineered, not learned from
bytes. If its dev accuracy is at or below label-linear's (≈ majority+small margin) or if dev
accuracy < majority floor, the residual features do not capture the generators and the family fails.
```

```python
"""label-resid: residual-feature logistic scorer for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features per 64-byte window (float64): running median-of-5 (clamped window) residual r = x - med,
normalized by the window std sx:
  f0 = max|r|/sx            (spike)
  f1 = mean|r|/sx           (frequency change -> sustained residual)
  f2 = |mean(x[:32])-mean(x[32:])|/sx   (level shift)
  f3 = max|diff(r)|/sx      (abrupt change)
  f4 = max|second difference of x|/sx   (roughness)
Logistic regression (full-batch GD, L2), threshold tuned on the tuning split (last 20% by file order),
final fit on all of train. weights.bin: magic "RDS1", int32 F, F*(mu,sd,w float64), bias, thr float64."""
import json, struct, sys

import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


NF = 5


def features(X):
    idx = np.arange(X.shape[1])
    med = np.empty_like(X)
    for i in range(X.shape[1]):
        lo, hi = max(0, i - 2), min(X.shape[1] - 1, i + 2)
        med[:, i] = np.median(X[:, lo:hi + 1], axis=1)
    r = X - med
    sx = X.std(axis=1)
    sx[sx == 0] = 1.0
    d1 = np.abs(np.diff(r, axis=1)).max(axis=1)
    d2 = np.abs(X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]).max(axis=1)
    F = np.stack([
        np.abs(r).max(axis=1),
        np.abs(r).mean(axis=1),
        np.abs(X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)),
        d1,
        d2,
    ], axis=1) / sx[:, None]
    return F


def fit(Z, y, steps=6000, lr=0.5, l2=1e-3):
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + l2 * w
        gb = g.mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    ns = n - n // 5  # tuning split = last 20% by file order
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    # threshold tuned on tuning split, model fit on all train
    wt, bt = fit(Z[ns:], y[ns:])
    logits = Z[ns:] @ wt + bt
    cands = np.unique(logits)
    best_t, best_a = 0.0, -1.0
    for t in cands:
        acc = ((logits > t).astype(np.float64) == y[ns:]).mean()
        if acc > best_a:
            best_a, best_t = acc, t
    w, b = fit(Z, y)
    out = struct.pack("<4si", b"RDS1", NF)
    for j in range(NF):
        out += struct.pack("<ddd", mu[j], sd[j], w[j])
    out += struct.pack("<dd", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the median-of-5 residual features (double precision, same definitions as train.py),
 * z-scores them with stored mu/sd, applies logistic weights and the tuned threshold.
 * weights.bin: "RDS1", int32 F, F*(mu,sd,w double), bias, thr double. */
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

static double median5(const double *v, int n) { /* insertion sort of <=5 values */
    double a[5];
    for (int i = 0; i < n; i++) a[i] = v[i];
    for (int i = 1; i < n; i++) { double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
        a[j + 1] = x; }
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24 || memcmp(wb, "RDS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 64 || nw != 8 + 24L * F + 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *P = (const double *)(wb + 8); /* mu,sd,w per feature */
    const double *par = P + 3L * F;
    double bias = par[0], thr = par[1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xd[64], med[64], r[64];
        for (int t = 0; t < 64; t++) xd[t] = (double)xi[t];
        for (int t = 0; t < 64; t++) {
            double w5[5]; int c = 0;
            for (int u = t - 2 < 0 ? 0 : t - 2; u <= (t + 2 > 63 ? 63 : t + 2); u++) w5[c++] = xd[u];
            med[t] = median5(w5, c);
            r[t] = xd[t] - med[t];
        }
        double mean = 0.0;
        for (int t = 0; t < 64; t++) mean += xd[t];
        mean /= 64.0;
        double va = 0.0, f[5] = {0, 0, 0, 0, 0};
        for (int t = 0; t < 64; t++) { double d = xd[t] - mean; va += d * d; }
        double sx = sqrt(va / 64.0);
        if (sx == 0.0) sx = 1.0;
        double arsum = 0.0, m1 = 0.0, m2 = 0.0;
        for (int t = 0; t < 64; t++) {
            double a = fabs(r[t]); arsum += a;
            if (a > f[0]) f[0] = a;
            if (t < 32) m1 += xd[t]; else m2 += xd[t];
        }
        f[1] = arsum / 64.0;
        f[2] = fabs(m1 / 32.0 - m2 / 32.0);
        for (int t = 0; t < 63; t++) { double d = fabs(r[t + 1] - r[t]); if (d > f[3]) f[3] = d; }
        for (int t = 0; t < 62; t++) {
            double d = fabs(xd[t + 2] - 2.0 * xd[t + 1] + xd[t]);
            if (d > f[4]) f[4] = d;
        }
        double logit = bias;
        for (int j = 0; j < F; j++) logit += P[3 * j + 2] * ((f[j] - P[3 * j]) / (P[3 * j + 1] != 0.0 ? P[3 * j + 1] : 1.0));
        unsigned char out = logit > thr ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, out};
        fwrite(rec, 1, 5, stdout);
    }
    free(wb); free(x);
    return 0;
}
```