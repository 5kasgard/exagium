```hypothesis
Family: label-feat-logreg — a fixed statistical feature extractor (mean/std/range of the rescaled samples,
first-difference stats, half-window mean/std contrast, half-window |diff| contrast for frequency change,
sign-change rate, lag-1 autocorrelation, max deviation from the mean) followed by a standardised L2 logistic
regression trained with full-batch Adam. The three anomaly types (spike, level shift, frequency change) are
near-linearly separable in these hand-built features, which a per-byte-table linear model on raw bytes cannot
represent (it has no temporal/derivative structure), so this should clearly beat label-linear's ~90% while
keeping inference at ~15 flops-heavy features per 64-byte item (a few hundred ns/item, comparable to
label-linear). Cost stays low because the model is D≈15 features, not 64*256 tables. Failure mode: if the
dev accuracy does not exceed label-linear's (majority floor 0.895) or the C feature code diverges from the
Python features, the family does not work and should be dropped.
```

```python
"""label-feat-logreg: fixed statistical features of a fixed-size byte window + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (computed on v = x*8/255 - 4): mean, std, range, mean|dv|, max dv, min dv, max|dv|, mean dv^2,
half-mean difference, std of each half, mean|dv| difference between halves, sign-change rate of dv,
lag-1 product mean, max |v - mean|. Standardised; Adam full-batch, bias offset tuned on the last 20% of
train (file order) by accuracy, then final model trained on all of train.
Weights: int32 magic 0x46455231, D, C, 0; float32 mu[D], sd[D], W[D][C] (row-major), b[C]."""
import json, struct, sys

import numpy as np

D = 15
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    dv = np.diff(v, axis=1)
    n = X.shape[0]
    F = np.empty((n, D))
    F[:, 0] = v.mean(1)
    F[:, 1] = v.std(1)
    F[:, 2] = v.max(1) - v.min(1)
    F[:, 3] = np.abs(dv).mean(1)
    F[:, 4] = dv.max(1)
    F[:, 5] = dv.min(1)
    F[:, 6] = np.abs(dv).max(1)
    F[:, 7] = (dv * dv).mean(1)
    F[:, 8] = v[:, :32].mean(1) - v[:, 32:].mean(1)
    F[:, 9] = v[:, :32].std(1)
    F[:, 10] = v[:, 32:].std(1)
    F[:, 11] = np.abs(dv[:, :31]).mean(1) - np.abs(dv[:, 32:]).mean(1)
    F[:, 12] = ((dv[:, 1:] * dv[:, :-1]) < 0).mean(1)
    F[:, 13] = (v[:, :-1] * v[:, 1:]).mean(1)
    F[:, 14] = np.abs(v - v.mean(1, keepdims=True)).max(1)
    return F


def fit(Z, y, iters):
    n, d = Z.shape
    C = int(y.max()) + 1
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((d, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, iters + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        g = (P - Y) / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    # tune a bias offset for accuracy on the tuning split (last 20% of train.in, file order)
    ntr = n - n // 5
    Wt, bt = fit(Z[:ntr], y[:ntr], ITERS)
    st = Z[ntr:] @ Wt + bt
    off = 0.0
    best = -1.0
    for o in np.linspace(-3.0, 3.0, 121):
        pred = st[:, 1] - st[:, 0] + o > 0
        acc = (pred == y[ntr:]).mean()
        if acc > best + 1e-12:
            best, off = acc, o
    # final model on all of train
    W, b = fit(Z, y, ITERS)
    b = b.astype(np.float64); b[1] += off; b[0] -= off / 1.0 if C == 2 else 0.0
    out = struct.pack("<4i", 0x46455231, D, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logreg inference: ./infer weights.bin in.rec N
 * Recomputes the same 15 features as train.py (double precision) and takes the argmax of
 * z @ W + b. Weights: int32 magic 0x46455231, D, C, 0; f32 mu[D], sd[D], W[D][C], b[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455231) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D < 1 || C < 1 || C > 256 || nw != 16L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + D;
    const float *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * D);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int m = (int)k;
        double v[256], dv[256];
        for (int j = 0; j < m; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < m - 1; j++) dv[j] = v[j + 1] - v[j];
        double mean = 0; for (int j = 0; j < m; j++) mean += v[j]; mean /= m;
        double var = 0, mn = v[0], mx = v[0];
        for (int j = 0; j < m; j++) { var += (v[j] - mean) * (v[j] - mean); if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
        var /= m;
        double a3 = 0, a7 = 0, dmax = dv[0], dmin = dv[0], admax = fabs(dv[0]);
        for (int j = 0; j < m - 1; j++) {
            a3 += fabs(dv[j]); a7 += dv[j] * dv[j];
            if (dv[j] > dmax) dmax = dv[j]; if (dv[j] < dmin) dmin = dv[j];
            if (fabs(dv[j]) > admax) admax = fabs(dv[j]);
        }
        a3 /= m - 1; a7 /= m - 1;
        int h1 = m / 2;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < h1; j++) m1 += v[j];
        for (int j = h1; j < m; j++) m2 += v[j];
        m1 /= h1; m2 /= m - h1;
        double s1 = 0; for (int j = 0; j < h1; j++) s1 += (v[j] - m1) * (v[j] - m1); s1 /= h1;
        double s2 = 0; for (int j = h1; j < m; j++) s2 += (v[j] - m2) * (v[j] - m2); s2 /= m - h1;
        double a11 = 0; for (int j = 0; j < h1 - 1 && j < m - 2; j++) a11 += fabs(dv[j]);
        int c11 = h1 - 1 > 0 ? h1 - 1 : 1;
        a11 /= c11;
        double a12 = 0; for (int j = h1; j < m - 1; j++) a12 += fabs(dv[j]);
        int c12 = m - 1 - h1 > 0 ? m - 1 - h1 : 1;
        a12 /= c12;
        int sc = 0; for (int j = 0; j + 1 < m - 1; j++) if (dv[j] * dv[j + 1] < 0) sc++;
        double a13 = 0; for (int j = 0; j < m - 1; j++) a13 += v[j] * v[j + 1]; a13 /= m - 1;
        double fmax = 0; for (int j = 0; j < m; j++) { double e = fabs(v[j] - mean); if (e > fmax) fmax = e; }
        F[0] = mean; F[1] = sqrt(var); F[2] = mx - mn;
        F[3] = a3; F[4] = dmax; F[5] = dmin; F[6] = admax; F[7] = a7;
        F[8] = m1 - m2; F[9] = sqrt(s1); F[10] = sqrt(s2);
        F[11] = a11 - a12; F[12] = (double)sc / (m - 2 > 0 ? m - 2 : 1);
        F[13] = a13; F[14] = fmax;
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int d = 0; d < D; d++) {
            double z = (F[d] - mu[d]) / (sd[d] != 0.0f ? sd[d] : 1.0f);
            for (int c = 0; c < C; c++) s[c] += z * W[(long)d * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```