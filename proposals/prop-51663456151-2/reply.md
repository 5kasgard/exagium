```hypothesis
Family: label-struct — a "structured-feature" family: a deterministic L2-regularized logistic
regression (Newton/IRLS, no RNG) over hand-crafted anomaly features computed from the raw 64
bytes: mean, std, the first 8 DFT bin magnitudes (sinusoid energy placement), log max magnitude,
max/second spectral ratio (frequency change spreads energy across bins), the max |x - smoothed x|
residual (catches an injected ±8sd spike), and |mean(second half) - mean(first half)| (level shift).
Why it should beat label-linear: the three anomaly types each map to an explicit low-dimensional
feature, so the decision boundary is nearly linear in this space, while label-linear must learn
per-byte tables from 4000 noisy examples. Features are computed identically (double precision) in
train.py and infer.c, so no learned per-byte table is needed: the weights file is just K z-score
stats, K weights, a bias and a tuned decision threshold (threshold chosen on the card's tuning
split, last 20% of train.in by file order; final fit uses all of train). Cost: ~64 samples x 8
sin/cos per item plus O(d) feature work — far fewer ops than the 64x256 table lookups plus dot
of label-linear. Falsification: if dev accuracy of this family does not exceed the label-linear
dev accuracy (or match it at clearly lower ns/item), the structured features are not capturing
the injected anomaly types and the family should be dropped.
```

```python
"""label-struct: structured-feature logistic regression for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless Newton)
Features (computed identically in infer.c, float64): mean, std, DFT magnitudes k=1..8,
log max magnitude, max/second magnitude ratio, max |x - (neighbour mean)|, half-mean difference.
Weights file: int32 magic 0x31465341, int32 d, int32 K; float32 mu[K], sd[K], w[K], b, thr."""
import json, math, struct, sys

import numpy as np

NF = 8            # DFT bins
LAM = 1e-3        # L2 on z-scored features
ITERS = 25

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def feats(X):
    # X: float64 (n, d) decoded sample values
    n, d = X.shape
    i = np.arange(d)
    ang = -2.0 * math.pi * np.outer(np.arange(1, NF + 1), i) / d
    cos, sin = np.cos(ang), np.sin(ang)                      # (NF, d)
    A = np.abs(X @ cos.T + 1j * (X @ sin.T)) * (2.0 / d)      # (n, NF)
    amax = A.max(axis=1)
    part = np.partition(A, -2, axis=1)
    asecond = part[:, -2]
    ratio = np.log(amax + 1e-9) - np.log(asecond + 1e-9)
    sm = np.empty_like(X)
    sm[:, 1:-1] = (X[:, :-2] + X[:, 2:]) * 0.5
    sm[:, 0] = X[:, 1]
    sm[:, -1] = X[:, -2]
    spk = np.abs(X - sm).max(axis=1)
    h = d // 2
    shift = np.abs(X[:, h:].mean(axis=1) - X[:, :h].mean(axis=1))
    return np.column_stack([X.mean(axis=1), X.std(axis=1) + 1e-12, A,
                            np.log(amax + 1e-9), ratio, spk, shift])

def fit(F, y):
    K = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Z = np.column_stack([Z, np.ones(len(Z))])
    w = np.zeros(K + 1)
    I = np.eye(K + 1) * LAM
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) + LAM * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + I
        step = np.linalg.solve(H + 1e-9 * np.eye(K + 1), g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return mu, sd, w[:K], w[K]

def pick_threshold(scores, y):
    order = np.argsort(scores, kind="stable")
    s, yy = scores[order], y[order]
    cands = np.concatenate([[s[0] - 1.0], (s[1:] + s[:-1]) * 0.5, [s[-1] + 1.0]])
    best, best_thr = -1.0, cands[0]
    for t in cands:
        acc = float(np.mean((s >= t).astype(np.int64) == yy))
        if acc > best:
            best, best_thr = acc, t
    return best_thr

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    X = raw.astype(np.float64) * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntune = n - (n // 5)                       # last 20% by file order = tuning split
    F = feats(X)
    mu, sd, w, b = fit(F, y)
    Zt = (F - mu) / sd
    scores = Zt @ w + b
    thr = pick_threshold(scores[ntune:], y[ntune:])
    out = struct.pack("<iii", 0x31465341, d, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<ff", b, thr)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-struct: ./infer weights.bin in.rec N
 * Features must mirror train.py::feats exactly (double precision, -ffp-contract=off).
 * Weights: int32 magic 0x31465341, int32 d, int32 K, float32 mu[K], sd[K], w[K], float32 b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8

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

static double feats[2 * NF + 5];

static void compute_feats(const unsigned char *xb, int d) {
    double mean = 0.0, m2 = 0.0;
    for (int i = 0; i < d; i++) mean += xb[i];
    mean = mean / d * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < d; i++) {
        double v = xb[i] * (8.0 / 255.0) - 4.0;
        double e = v - mean; m2 += e * e;
    }
    double sd = sqrt(m2 / d) + 1e-12;
    double A[NF], amax = -1.0, asecond = -1.0;
    for (int kf = 0; kf < NF; kf++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < d; i++) {
            double v = xb[i] * (8.0 / 255.0) - 4.0;
            double a = -2.0 * M_PI * (double)(kf + 1) * (double)i / (double)d;
            re += v * cos(a); im += v * sin(a);
        }
        A[kf] = 2.0 / d * sqrt(re * re + im * im);
    }
    for (int kf = 0; kf < NF; kf++) {
        if (A[kf] > amax) { asecond = amax; amax = A[kf]; }
        else if (A[kf] > asecond) asecond = A[kf];
    }
    double spk = 0.0;
    for (int i = 0; i < d; i++) {
        double v = xb[i] * (8.0 / 255.0) - 4.0;
        double s;
        if (i == 0) s = xb[1] * (8.0 / 255.0) - 4.0;
        else if (i == d - 1) s = xb[d - 2] * (8.0 / 255.0) - 4.0;
        else s = 0.5 * ((xb[i - 1] * (8.0 / 255.0) - 4.0) + (xb[i + 1] * (8.0 / 255.0) - 4.0));
        double e = fabs(v - s);
        if (e > spk) spk = e;
    }
    int h = d / 2;
    double m1 = 0.0, m2h = 0.0;
    for (int i = 0; i < h; i++) m1 += xb[i];
    for (int i = h; i < d; i++) m2h += xb[i];
    m1 = m1 / h * (8.0 / 255.0) - 4.0;
    m2h = m2h / (d - h) * (8.0 / 255.0) - 4.0;
    feats[0] = mean; feats[1] = sd;
    for (int kf = 0; kf < NF; kf++) feats[2 + kf] = A[kf];
    feats[2 + NF] = log(amax + 1e-9);
    feats[3 + NF] = log(amax + 1e-9) - log(asecond + 1e-9);
    feats[4 + NF] = spk;
    feats[5 + NF] = fabs(m2h - m1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ASF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4);
    if (d < 4 || d > 4096 || K != 2 * NF + 6 ||
        nw != 12L + 4L * (3L * K + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + K, *w = sd + K;
    float bias, thr;
    memcpy(&bias, w + K, 4); memcpy(&thr, w + K + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, d);
        double s = bias;
        for (int j = 0; j < K; j++)
            s += (double)w[j] * ((feats[j] - (double)mu[j]) / (double)sd[j]);
        out = (s >= (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```