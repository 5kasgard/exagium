```hypothesis
Family: label-anofeat — a signal-processing feature extractor (mean, std, half-window mean shift,
max/mean first difference, max second difference, and log DFT magnitudes at bins 1..10) feeding a
binary logistic regression with an accuracy-tuned decision threshold, all computed deterministically
in numpy (train) and plain C (infer).
Why: the three injected anomaly types are each linearly visible in these features — spikes blow up
max |d1|/|d2|, level shifts blow up the half-mean difference, frequency changes move DFT energy to
other bins — so a 17-feature linear model should separate far better than 64×256 raw-byte tables
learned by the label-linear family, at a fraction of the inference cost (~17 MACs + 10 DFT bins).
Failure mode: if dev accuracy does not exceed label-linear's (or majority+ margin), the features are
not capturing the anomaly generator and the family should be dropped.
```

```python
"""label-anofeat: signal features + threshold-tuned logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features: mean, std, |mean(half2)-mean(half1)|, max|d1|, mean|d1|, max|d2|, log1p|DFT_k| k=1..K.
Binary logistic: score = w.z + b; class 1 iff score > t, t tuned on the last 20% of train (file order),
then the model is retrained on all of train. Weights: magic 'ANF1', int32 F, int32 d, float32 mu[F],
sd[F], w[F], b, t."""
import json, struct, sys

import numpy as np

K, ITERS, LR, L2 = 10, 4000, 1.0, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, d):
    x = X.astype(np.float64)
    m = x.mean(1)
    s = x.std(1)
    half = np.abs(x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1))
    a1 = np.abs(np.diff(x, axis=1))
    a2 = np.abs(np.diff(x, n=2, axis=1))
    mag = np.log1p(np.abs(np.fft.rfft(x, axis=1)[:, 1:K + 1]))
    return np.column_stack([m, s, half, a1.max(1), a1.mean(1), a2.max(1), mag])


def fit(Z, y):
    n, F = Z.shape
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    A = features(X, d)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    Z = (A - mu) / sd

    # tune the threshold on the last 20% of train (file order) using a model fit on the rest
    n_t = len(y) - len(y) // 5
    w0, b0 = fit(Z[:n_t], y[:n_t])
    sc = Z[n_t:] @ w0 + b0
    cands = np.unique(np.concatenate([[-np.inf], (np.sort(sc)[:-1] + np.sort(sc)[1:]) / 2.0, [np.inf]]))
    yt = y[n_t:]
    best_t, best_acc = 0.5, -1.0
    for t in cands:
        acc = ((sc > t).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t

    # retrain on all of train
    w, b = fit(Z, y)
    out = struct.pack("<4sii", b"ANF1", Z.shape[1], d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<ff", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Weights: magic 'ANF1', int32 F, int32 d, float32 mu[F], sd[F], w[F], float32 b, t.
 * Features (double): mean, std, |mean(half2)-mean(half1)|, max|d1|, mean|d1|, max|d2|,
 * log1p|DFT_k| for k=1..F-6. Output: class 1 iff (f-mu)/sd . w + b > t. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, d;
    memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (F <= 6 || d <= 0 || nw != 12L + 12L * F + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bf, tf;
    memcpy(&bf, wb + 12 + 12L * F, 4);
    memcpy(&tf, wb + 12 + 12L * F + 4, 4);
    double b = bf, t = tf;
    int K = F - 6;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0.0;
        for (int j = 0; j < d; j++) m += xi[j];
        m /= d;
        double v = 0.0;
        for (int j = 0; j < d; j++) { double e = xi[j] - m; v += e * e; }
        double sdv = sqrt(v / d);
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < d / 2; j++) m1 += xi[j];
        for (int j = d / 2; j < d; j++) m2 += xi[j];
        m1 /= d / 2; m2 /= d - d / 2;
        double mx1 = 0.0, s1 = 0.0, mx2 = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs((double)xi[j + 1] - xi[j]);
            if (a > mx1) mx1 = a;
            s1 += a;
        }
        for (int j = 0; j + 2 < d; j++) {
            double a = fabs((double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j]);
            if (a > mx2) mx2 = a;
        }
        fv[0] = m; fv[1] = sdv; fv[2] = fabs(m2 - m1);
        fv[3] = mx1; fv[4] = s1 / (d - 1); fv[5] = mx2;
        for (int kk = 1; kk <= K; kk++) {
            double ang = 2.0 * M_PI * kk / d, c = cos(ang), s = sin(ang);
            double rc = 1.0, rs = 0.0, re = 0.0, im = 0.0;
            for (int j = 0; j < d; j++) {
                re += xi[j] * rc;
                im -= xi[j] * rs;
                double nc = rc * c - rs * s;
                rs = rs * c + rc * s;
                rc = nc;
            }
            fv[5 + kk] = log1p(sqrt(re * re + im * im));
        }
        double sc = b;
        for (int j = 0; j < F; j++) sc += ((fv[j] - mu[j]) / sd[j]) * w[j];
        cls[0] = sc > t ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```