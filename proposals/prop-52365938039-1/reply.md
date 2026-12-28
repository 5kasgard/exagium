```hypothesis
Family: label-resid (hand-crafted residual/structural features + logistic regression).
The three anomaly types in the card are structurally simple on a 64-sample noisy sinusoid: a single spike
shows up as a huge second difference; a level shift shows up in half-mean difference and CUSUM drift; a
frequency change shows up as spread in per-quarter zero-crossing rates and variances. Eight cheap features
capture all three, and a linear model on standardized features should beat a raw-byte linear/table model
(label-linear), which must learn these operators implicitly from 256-way byte lookups. Cost: O(64) double
ops per item, far below 64 table lookups × W accumulators? comparable, but no 64·256·C weight table, so
weights are ~200 bytes and inference is a few hundred ns/item. Falsifier: if dev accuracy of label-resid
does not exceed label-linear's (and majority ≈ 0.895), the features do not separate the anomaly types and
the family should be dropped.
```

```python
"""label-resid: hand-crafted structural features + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (on decoded samples x = b*8/255 - 4): max |second difference|, |half-mean difference|, max |CUSUM|/n,
per-quarter zero-crossing-rate spread, per-quarter variance spread, max |first difference|, range,
max|x| - mean|x|. Standardize, full-batch GD logistic regression. Decision threshold chosen on the card's
tuning split (last 20% of train.in, file order), then refit on all of train. Threshold ties prefer class 0.
Weights: int32 magic 'FEAT', F, C(=2); float64 mu[F], sd[F], w[F], b, t0 (logit-space threshold)."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454154  # "FEAT"
GD_ITERS, GD_LR, L2 = 4000, 0.5, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[1]
    m = X.mean(axis=1, keepdims=True)
    Xc = X - m
    f0 = np.abs(X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]).max(axis=1)
    f1 = np.abs(X[:, n // 2:].mean(axis=1) - X[:, :n // 2].mean(axis=1))
    f2 = np.abs(np.cumsum(Xc, axis=1)).max(axis=1) / n
    s = (Xc[:, 1:] * Xc[:, :-1] < 0).astype(np.float64)
    q = n // 4
    rates = np.stack([s[:, i * q:(i + 1) * q].mean(axis=1) for i in range(4)], axis=1)
    f3 = rates.max(axis=1) - rates.min(axis=1)
    v = X.reshape(-1, 4, q).var(axis=2)
    f4 = v.max(axis=1) - v.min(axis=1)
    f5 = np.abs(np.diff(X, axis=1)).max(axis=1)
    f6 = X.max(axis=1) - X.min(axis=1)
    f7 = np.abs(X).max(axis=1) - np.abs(X).mean(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def fit(Z, y):
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(GD_ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        w -= GD_LR * (Z.T @ (p - y) / n + L2 * w)
        b -= GD_LR * (p - y).mean()
    return w, b


def pick_threshold(logit, y):
    order = np.argsort(logit, kind="stable")
    ls, ys = logit[order], y[order]
    cands = np.concatenate([[-1e18], (ls[1:] + ls[:-1]) / 2.0, [ls[-1] + 1.0]])
    best_tau, best_acc = 0.0, -1.0
    for tau in cands:
        acc = ((ls > tau).astype(np.int64) == ys).mean()
        if acc > best_acc + 1e-15:
            best_acc, best_tau = acc, tau
    return float(best_tau), float(best_acc)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(y)
    cut = n - n // 5  # tuning split: last 20%, file order

    Ft = feats(X[:cut])
    mu, sd = Ft.mean(0), Ft.std(0)
    sd[sd == 0.0] = 1.0
    w, b = fit((Ft - mu) / sd, y[:cut])
    tau, acc = pick_threshold(((feats(X[cut:]) - mu) / sd) @ w + b, y[cut:])

    Fa = feats(X)
    mu, sd = Fa.mean(0), Fa.std(0)
    sd[sd == 0.0] = 1.0
    w, b = fit((Fa - mu) / sd, y)
    logits = ((Fa - mu) / sd) @ w + b
    tr_acc = ((logits > tau).astype(np.int64) == y).mean()

    out = struct.pack("<Iii", MAGIC, 8, 2)
    out += np.concatenate([mu, sd, w, [b, tau]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)
    print("tune acc %.4f tau %.4f | train acc %.4f" % (acc, tau, tr_acc), file=sys.stderr)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — same features as train.py, logistic decision.
 * Weights: int32 magic 'FEAT', F, C(=2); float64 mu[F], sd[F], w[F], b, t0. Output: one byte class per item. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 8
#define D 64
#define MAGIC 0x46454154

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

static double fabs1(double x) { return x < 0 ? -x : x; }
static double fmax1(double a, double b) { return a > b ? a : b; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "FEAT", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t fi, ci;
    memcpy(&fi, wb + 4, 4); memcpy(&ci, wb + 8, 4);
    if (fi != F || ci != 2 || nw != 12 + 8L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 12);
    const double *mu = W, *sd = W + F, *w = W + 2 * F;
    double bias = W[3 * F], t0 = W[3 * F + 1];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[D], xc[D];
    double feat[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { xf[j] = (double)xi[j] * (8.0 / 255.0) - 4.0; mean += xf[j]; }
        mean /= D;
        for (int j = 0; j < D; j++) xc[j] = xf[j] - mean;

        double m0 = 0.0, m1 = 0.0; /* half means */
        for (int j = 0; j < D / 2; j++) m0 += xf[j];
        for (int j = D / 2; j < D; j++) m1 += xf[j];
        m0 /= D / 2; m1 /= D / 2;

        double cs = 0.0, csmax = 0.0, sd2max = 0.0, d1max = 0.0, mn = xf[0], mx = xf[0], amax = fabs1(xf[0]), asum = 0.0;
        for (int j = 0; j < D; j++) {
            cs += xc[j]; double a = fabs1(cs); if (a > csmax) csmax = a;
            if (xf[j] < mn) mn = xf[j];
            if (xf[j] > mx) mx = xf[j];
            double aa = fabs1(xf[j]); asum += aa; if (aa > amax) amax = aa;
        }
        for (int j = 1; j < D - 1; j++) {
            double s2 = fabs1(xf[j + 1] - 2.0 * xf[j] + xf[j - 1]);
            if (s2 > sd2max) sd2max = s2;
        }
        for (int j = 1; j < D; j++) {
            double d1 = fabs1(xf[j] - xf[j - 1]);
            if (d1 > d1max) d1max = d1;
        }
        int q = D / 4;
        double rates[4], v[4];
        for (int b4 = 0; b4 < 4; b4++) {
            int zc = 0; double sv = 0.0, svv = 0.0;
            for (int j = b4 * q; j < (b4 + 1) * q; j++) {
                if (j > 0 && xc[j] * xc[j - 1] < 0.0) zc++;
                sv += xf[j] * xf[j]; svv += xf[j];
            }
            rates[b4] = (double)zc / q;
            double mv = svv / q;
            v[b4] = sv / q - mv * mv;
        }
        double rmin = rates[0], rmax = rates[0], vmin = v[0], vmax = v[0];
        for (int b4 = 1; b4 < 4; b4++) {
            rmin = fmin1(rates[b4] < rmin ? rates[b4] : rmin, rmin); if (rates[b4] > rmax) rmax = rates[b4];
            if (v[b4] < vmin) vmin = v[b4]; if (v[b4] > vmax) vmax = v[b4];
        }
        feat[0] = sd2max;
        feat[1] = fabs1(m1 - m0);
        feat[2] = csmax / D;
        feat[3] = rmax - rmin;
        feat[4] = vmax - vmin;
        feat[5] = d1max;
        feat[6] = mx - mn;
        feat[7] = amax - asum / D;

        double logit = bias;
        for (int j = 0; j < F; j++) logit += w[j] * ((feat[j] - mu[j]) / sd[j]);
        unsigned char cls = logit > t0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```