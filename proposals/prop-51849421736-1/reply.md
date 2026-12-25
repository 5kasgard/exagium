```hypothesis
Family: label-sigstat — an engineered signal-statistics detector for fixed-length numeric windows.
Rationale: anomalies here are physically defined (8 sd spike, 6 sd level shift, frequency change), so
features built from robust location/scale, max split-mean shift, second-difference interpolation
residual, and first/second-half derivative energy + autocorrelation directly separate the classes;
a 7-feature logistic + tuned threshold should beat a 16k-parameter byte-table linear model that must
learn these statistics implicitly, and inference is ~10x cheaper (no 64x256 table lookups).
Test: if dev accuracy of sigstat < label-linear (or equal at higher ns/item), the hypothesis fails —
e.g. if frequency-change windows are not separable by these statistics.
Deterministic: full-batch GD, fixed iterations, no RNG. Weights: MAGIC_SGS1, F, mu, sd, w, b, thr.
```

```python
"""label-sigstat: engineered signal-statistics logistic detector for fixed-size byte windows
(python3 -s -P train.py card.json train.in train.key weights.bin; deterministic, no RNG).
Features (per window, bytes decoded x = b/255*8 - 4):
 0 max |x - median| / (1.4826*MAD)                     (spike)
 1 max over split points |mean(left) - mean(right)|/sd (level shift)
 2 max |x_t - (x_{t-1}+x_{t+1})/2| / sd                (single-point spike)
 3 |mean(2nd half) - mean(1st half)| / sd              (midpoint shift)
 4 mean|diff| 2nd half - mean|diff| 1st half           (frequency change)
 5 std(2nd half) / (std(1st half)+eps)                 (energy change)
 6 lag-1 autocorr(1st half) - lag-1 autocorr(2nd half) (frequency change)
Logistic regression (full-batch GD), threshold tuned on the card's tuning split
(last 20% of train.in, file order), then refit on all of train.
Weights: int32 magic 0x53475331, F; float32 mu[F], sd[F], w[F], b, thr."""
import json, struct, sys

import numpy as np

F_ITERS, LR = 3000, 0.5
MAGIC = 0x53475331
EPS = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1) * 1.4826 + EPS
    f0 = np.max(np.abs(x - med), axis=1) / mad
    sd = x.std(axis=1) + EPS
    c = np.cumsum(x, axis=1)
    tot = c[:, -1:]
    idx = np.arange(1, d)
    left = c[:, :-1] / idx
    right = (tot - c[:, :-1]) / (d - idx)
    f1 = np.max(np.abs(left - right), axis=1) / sd
    inner = (x[:, :-2] + x[:, 2:]) * 0.5
    f2 = np.max(np.abs(x[:, 1:-1] - inner), axis=1) / sd
    h = d // 2
    f3 = np.abs(x[:, h:].mean(1) - x[:, :h].mean(1)) / sd
    dif = np.abs(np.diff(x, axis=1))
    f4 = dif[:, h - 1:].mean(1) - dif[:, :h].mean(1) if d > 2 else np.zeros(n)
    s1 = x[:, :h].std(1) + EPS
    s2 = x[:, h:].std(1) + EPS
    f5 = s2 / s1

    def ac1(z):
        zc = z - z.mean(1, keepdims=True)
        den = (zc * zc).sum(1) + EPS
        return (zc[:, 1:] * zc[:, :-1]).sum(1) / den
    f6 = ac1(x[:, :h]) - ac1(x[:, h:])
    return np.stack([f0, f1, f2, f3, f4, f5, f6], axis=1)


def fit(Fx, y, iters):
    mu, sg = Fx.mean(0), Fx.std(0) + EPS
    Z = (Fx - mu) / sg
    w = np.zeros(Fx.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= LR * (Z.T @ g) / n
        b -= LR * g.mean()
    return mu, sg, w, b


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    ntun = n - n * 4 // 5  # last 20% by file order is the tuning split
    nfit = n - ntun
    Fx = features(X)

    mu, sg, w, b = fit(Fx[:nfit], y[:nfit], F_ITERS)
    sc = ((Fx[nfit:] - mu) / sg) @ w + b
    yt = y[nfit:]
    # threshold sweep: maximize accuracy on tuning split (ties -> lower threshold)
    order = np.argsort(sc, kind="stable")
    ss, yy = sc[order], yt[order]
    pos = yy.sum()
    tp = pos - np.cumsum(yy)      # positives above cut
    fp = (len(yy) - pos) - (np.cumsum(1 - yy))
    accs = (tp + (len(yy) - np.arange(1, len(yy) + 1) - fp)) / len(yy)
    best_i = int(np.argmax(accs))
    thr = 0.5 * (ss[best_i] + ss[best_i + 1]) if best_i + 1 < len(ss) else ss[best_i] + 1e-9

    mu, sg, w, b = fit(Fx, y, F_ITERS)
    out = struct.pack("<2i", MAGIC, Fx.shape[1])
    out += mu.astype("<f8").tobytes() + sg.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<3d", float(b), float(thr), 0.0)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigstat inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x53475331, F; float64 mu[F], sd[F], w[F], b, thr, pad.
 * Per record of d bytes: decode x = b/255*8-4, compute F statistics, z-score,
 * logistic score s; output 1 if s > thr else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64
#define EPS 1e-6

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&c, 1, 1, f);
}

static double med(double *a, int n) { /* copy then insertion sort (n small) */
    double t[4096]; if (n > 4096) n = 4096;
    memcpy(t, a, sizeof(double) * n);
    for (int i = 1; i < n; i++) { double v = t[i]; int j = i - 1;
        while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; j--; } t[j + 1] = v; }
    return (n & 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (nw - 16) % 8 != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x53475331 || F < 1 || F > MAXF ||
        nw != 16 + 8L * (3L * F + 3)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F, *w = sd + F;
    double b = w[F], thr = w[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * 4096);
    double *fx = malloc(sizeof(double) * MAXF);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k < 3 || (int)k > 4096) { fprintf(stderr, "bad item length\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        int d = (int)k, h = d / 2;
        for (int t = 0; t < d; t++) xs[t] = (double)r[t] / 255.0 * 8.0 - 4.0;
        double m = med(xs, d), mm = 0;
        for (int t = 0; t < d; t++) { double a = fabs(xs[t] - m); if (a > mm) mm = a; }
        double mad = med(xs, d); /* placeholder replaced below */
        /* MAD: median of |x - m| */
        for (int t = 0; t < d; t++) xs[t] = fabs(xs[t] - m);
        mad = med(xs, d) * 1.4826 + EPS;
        for (int t = 0; t < d; t++) xs[t] = (double)r[t] / 255.0 * 8.0 - 4.0;
        fx[0] = mm / mad;
        /* mean, sd */
        double s = 0, s2 = 0;
        for (int t = 0; t < d; t++) { s += xs[t]; s2 += xs[t] * xs[t]; }
        double mean = s / d, sdv = sqrt(s2 / d - mean * mean) + EPS;
        /* max split mean diff */
        double cl = 0, best = 0;
        for (int sp = 1; sp < d; sp++) {
            cl += xs[sp - 1];
            double diff = fabs(cl / sp - (s - cl) / (d - sp));
            if (diff > best) best = diff;
        }
        fx[1] = best / sdv;
        /* interpolation residual */
        double r2 = 0;
        for (int t = 1; t < d - 1; t++) {
            double a = fabs(xs[t] - 0.5 * (xs[t - 1] + xs[t + 1]));
            if (a > r2) r2 = a;
        }
        fx[2] = r2 / sdv;
        double m1 = 0, m2 = 0;
        for (int t = 0; t < h; t++) m1 += xs[t];
        for (int t = h; t < d; t++) m2 += xs[t];
        m1 /= h; m2 /= (d - h);
        fx[3] = fabs(m2 - m1) / sdv;
        /* mean |diff| halves */
        double ad1 = 0, ad2 = 0;
        for (int t = 1; t < h; t++) ad1 += fabs(xs[t] - xs[t - 1]);
        for (int t = h + 1; t < d; t++) ad2 += fabs(xs[t] - xs[t - 1]);
        fx[4] = (ad2 / (d - h - 1)) - (ad1 / (h - 1 > 0 ? h - 1 : 1));
        /* std halves */
        double v1 = 0, v2 = 0;
        for (int t = 0; t < h; t++) v1 += (xs[t] - m1) * (xs[t] - m1);
        for (int t = h; t < d; t++) v2 += (xs[t] - m2) * (xs[t] - m2);
        fx[5] = (sqrt(v2 / (d - h)) + EPS) / (sqrt(v1 / h) + EPS);
        /* lag-1 autocorr halves */
        double a1 = 0, a2 = 0;
        for (int t = 1; t < h; t++) a1 += (xs[t] - m1) * (xs[t - 1] - m1);
        for (int t = h + 1; t < d; t++) a2 += (xs[t] - m2) * (xs[t - 1] - m2);
        fx[6] = a1 / (v1 + EPS) - a2 / (v2 + EPS);
        double z = b;
        for (int j = 0; j < F; j++) z += w[j] * ((fx[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-z));
        put_rec(stdout, p > thr ? 1 : 0);
    }
    return 0;
}
```