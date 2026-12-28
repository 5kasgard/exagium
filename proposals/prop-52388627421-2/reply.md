```hypothesis
Family: label-anomstat — hand-crafted residual/change-point statistics per 64-byte window (median-filter residual peak/mean/std, first/second difference energy, half-window mean shift, local-slope energy shift, spike-vs-rolling-mean gap), fed to a weighted logistic regression with an accuracy-tuned decision threshold.
Why: anomalies here are injected, local, structured events (spike, +6sd level shift, frequency change); these statistics are near-sufficient for all three, while label-linear must learn them from raw per-byte tables with ~4000 examples and 10% positives. Should beat label-linear's dev accuracy (majority floor ~0.90) at far lower per-item cost (O(d) arithmetic, tiny weights).
Falsified if dev accuracy ≤ label-linear's, or if per-item instructions are higher.
```

```python
"""label-anomstat: residual/change-point statistics + weighted logistic regression with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features (12, float64): mean, std, mean|d1|, max|d1|, mean|d2|, max|d2|, |half-mean shift|,
max|x-medfilt5|, mean|x-medfilt5|, std(x-medfilt5), |mean|d1| half shift|, max|m4-x| (m4 = mean of next 4).
Weights format: int32 magic 0x414D5331, F, C, 0; then float64: threshold, mean[F], sd[F], W[F][C], b[C].
Settings (threshold) are chosen on the tuning split = last 20% of train.in (file order); model is trained on all of train."""
import json, struct, sys

import numpy as np

MAGIC, D = 0x414D5331, 64
F = 12
LR, STEPS, POS_BOOST = 0.05, 4000, 1.0  # pos weight = neg/pos ratio (>=1)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n, d = x.shape
    d1 = np.abs(np.diff(x, axis=1))
    d2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])
    med = np.empty_like(x)
    for i in range(d):
        med[:, i] = np.median(x[:, max(0, i - 2):min(d, i + 3)], axis=1)
    r = x - med
    c = np.cumsum(x, axis=1)
    m4 = (c[:, 5:] - c[:, :-5]) / 4.0
    cols = [
        x.mean(1),
        x.std(1),
        d1.mean(1), d1.max(1),
        d2.mean(1), d2.max(1),
        np.abs(x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1)),
        np.abs(r).max(1), np.abs(r).mean(1), r.std(1),
        np.abs(d1[:, d // 2:].mean(1) - d1[:, :d // 2 - 1].mean(1)),
        np.abs(m4 - x[:, :d - 4]).max(1),
    ]
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    A = feats(X)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (A - mu) / sd
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(F + 1)
    cw = np.where(y > 0, (n - y.sum()) / max(y.sum(), 1.0) * POS_BOOST, 1.0)
    cw_sum = cw.sum()
    m = np.zeros(F + 1)
    v = np.zeros(F + 1)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (cw * (p - y)) / cw_sum
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # threshold on the tuning split: last 20% of train (file order); ties -> smallest threshold
    p_all = 1.0 / (1.0 + np.exp(-(Z @ w)))
    n_t = max(1, n // 5)
    ts, ys = p_all[n - n_t:], y[n - n_t:]
    best_t, best_acc = 0.5, -1.0
    for th in np.arange(0.02, 0.9805, 0.005):
        acc = float(((ts >= th).astype(np.int64) == ys.astype(np.int64)).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(th)
    W = w[:F]
    b = w[F] - float((mu / sd) @ W)  # fold standardization into raw-feature space: score = W.f + b_raw
    W = W / sd
    out = struct.pack("<4i", MAGIC, F, 2, 0)
    out += struct.pack("<d", best_t)
    out += mu.astype("<d").tobytes() + sd.astype("<d").tobytes()
    out += W.astype("<d").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomstat: ./infer weights.bin in.rec N
 * Reads weights.bin (see train.py for format), computes the 12 statistics per 64-byte record,
 * scores with logistic weights, applies the tuned threshold, emits one byte (0/1) per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 12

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

static void features(const unsigned char *xb, double *f) {
    double x[D], med[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > D ? D : i + 3, c = 0;
        double w[5];
        for (int j = lo; j < hi; j++) {
            int k = c++;
            while (k > 0 && w[k - 1] > x[j]) { w[k] = w[k - 1]; k--; }
            w[k] = x[j];
        }
        med[i] = (c & 1) ? w[c / 2] : (w[c / 2 - 1] + w[c / 2]) / 2.0;
    }
    double s = 0, ss = 0;
    for (int i = 0; i < D; i++) { s += x[i]; ss += x[i] * x[i]; }
    double mean = s / D, var = ss / D - mean * mean;
    if (var < 0) var = 0;
    f[0] = mean; f[1] = sqrt(var);
    double m1 = 0, mx1 = 0, m2 = 0, mx2 = 0, m1a = 0, m1b = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(x[i + 1] - x[i]);
        m1 += a; if (a > mx1) mx1 = a;
        if (i < D / 2 - 1) m1a += a;
        if (i >= D / 2) m1b += a;
    }
    f[2] = m1 / (D - 1); f[3] = mx1;
    f[10] = fabs(m1b / (D / 2 - 1) - m1a / (D / 2 - 1));
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        m2 += a; if (a > mx2) mx2 = a;
    }
    f[4] = m2 / (D - 2); f[5] = mx2;
    f[6] = fabs(2.0 * (s / D) - 2.0 * s / D); /* placeholder, replaced below */
    {   double sa = 0, sb = 0;
        for (int i = 0; i < D / 2; i++) { sa += x[i]; sb += x[i + D / 2]; }
        f[6] = fabs(sb / (D / 2) - sa / (D / 2));
    }
    double mr = 0, mxr = 0, rr = 0, rmean = 0;
    for (int i = 0; i < D; i++) { double a = fabs(x[i] - med[i]); mr += a; if (a > mxr) mxr = a; rmean += a; }
    rmean /= D;
    for (int i = 0; i < D; i++) { double d = x[i] - med[i]; rr += d * d; }
    f[7] = mxr; f[8] = mr / D; f[9] = sqrt(rr / D);
    double mg = 0;
    for (int i = 0; i <= D - 5; i++) {
        double m4 = (x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4]) / 4.0;
        double a = fabs(m4 - x[i]);
        if (a > mg) mg = a;
    }
    f[11] = mg;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x4d || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t fm, f, c, pad;
    memcpy(&fm, wb, 4); memcpy(&f, wb + 4, 4); memcpy(&c, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (f != F || c != 2 || nw != 16 + 8L * (1 + 2 * F + (long)F * c + c)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *W8 = (const double *)(wb + 16);
    double thr = W8[0];
    const double *mu = W8 + 1, *sd = W8 + 1 + F, *W = W8 + 1 + 2 * F, *b = W8 + 1 + 2 * F + (long)F * c;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double fv[F], score = b[0];
        features(xi, fv);
        for (int j = 0; j < F; j++) score += W[(long)j * c] * ((fv[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-score));
        unsigned char out = p >= thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```