```hypothesis
Family: label-sigfeat — hand-crafted signal-statistics features (spike residual vs neighbor mean, best-split mean shift, zero-crossing-rate change between window halves, max first difference) fed to a small logistic model, with the decision threshold tuned on the card's tuning split (last 20% of train.in).
Why: the three injected anomaly types (point spike ±8sd, level shift +6sd, frequency change) each map almost linearly onto one of these features, so a 4-parameter model should separate them far better than 64 per-byte z-scored linear tables, which must learn time-global weights and cannot express "one sample deviates from its neighbours". It should beat label-linear on dev accuracy at ~100x lower infer cost (a handful of passes over 64 bytes, no 64x256 table lookups).
Falsification: if dev accuracy of the thresholded feature model does not exceed the label-linear dev accuracy (and cannot match it at lower ns/item), the features do not capture the injected anomalies and the family fails.
```

```python
"""label-sigfeat: hand-crafted signal features + logistic regression + tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-sample window s (bytes decoded as s = b*8/255 - 4):
  f0 spike:  max_i |s[i] - mean(neighbours of i)|
  f1 shift:  max over split t of |mean(s[:t]) - mean(s[t:])|
  f2 freq:   |zero-crossings(first half) - zero-crossings(second half)| after per-half mean removal
  f3 diff:   max_i |s[i+1] - s[i]|
Logistic regression (full-batch GD, L2), features standardized; decision threshold tuned for accuracy on the
tuning split (last 20% of train.in, file order), then weights fit on all of train.
Weights file: int32 magic 0x53464731, int32 nf; float64 mu[nf], sd[nf], w[nf], bias, threshold."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 3000, 0.5, 1e-3
MAGIC = 0x53464731


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(s):
    n = len(s)
    f0 = 0.0
    for i in range(n):
        if i == 0:
            m = s[1]
        elif i == n - 1:
            m = s[n - 2]
        else:
            m = 0.5 * (s[i - 1] + s[i + 1])
        r = abs(s[i] - m)
        if r > f0:
            f0 = r
    cs = np.cumsum(s)
    tot = cs[-1]
    ts = np.arange(1, n)
    f1 = float(np.max(np.abs(cs[:-1] / ts - (tot - cs[:-1]) / (n - ts))))
    h = n // 2

    def zc(v):
        v = v - v.mean()
        return int(np.sum(v[:-1] * v[1:] < 0))

    f2 = float(abs(zc(s[:h]) - zc(s[h:2 * h]))) if 2 * h == n else float(abs(zc(s[:h]) - zc(s[h:])))
    f3 = float(np.max(np.abs(np.diff(s))))
    return np.array([f0, f1, f2, f3], dtype=np.float64)


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    d = len(recs[0])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    s = X * 8.0 / 255.0 - 4.0
    y = np.array([k[0] for k in keys], dtype=np.float64)
    n = len(y)
    F = np.stack([features(s[i]) for i in range(n)])

    # tune the threshold on the tuning split (last 20%, file order)
    nt = n - n // 5
    F_tune, y_tune = F[nt:], y[nt:]

    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(F.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) / n
        w -= LR * (Z.T @ g + L2 * w)
        b -= LR * g.sum()
    st = (F_tune - mu) / sd @ w + b
    best_thr, best_acc = 1e18, -1.0
    for thr in np.unique(st):
        acc = float(np.mean((st >= thr) == (y_tune == 1)))
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)

    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<2d", float(b), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the same signal features as train.py (see there), standardizes, applies the logistic
 * weights, and thresholds. Output record: one byte, 0 or 1.
 * Weights: int32 magic 0x53464731, int32 nf, float64 mu[nf], sd[nf], w[nf], bias, threshold. */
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

#define MAXD 4096

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x47 || wb[2] != 0x46 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int nf = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nf < 1 || nf > 64 || nw != 8 + (long)nf * 8 * 3 + 16) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    double bias, thr;
    memcpy(&bias, w + nf, 8); memcpy(&thr, w + nf + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[MAXD], cs[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k > MAXD) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        int n = (int)k;
        double tot = 0.0;
        for (int j = 0; j < n; j++) { s[j] = xi[j] * 8.0 / 255.0 - 4.0; tot += s[j]; }
        /* f0: spike */
        cs[0] = s[0];
        for (int j = 1; j < n; j++) cs[j] = cs[j - 1] + s[j];
        double f0 = 0.0;
        for (int j = 0; j < n; j++) {
            double m = j == 0 ? s[1] : (j == n - 1 ? s[n - 2] : 0.5 * (s[j - 1] + s[j + 1]));
            double r = fabs(s[j] - m);
            if (r > f0) f0 = r;
        }
        /* f1: best-split mean shift */
        double f1 = 0.0;
        for (int t = 1; t < n; t++) {
            double a = cs[t - 1] / t, b = (tot - cs[t - 1]) / (n - t);
            double r = fabs(a - b);
            if (r > f1) f1 = r;
        }
        /* f2: zero-crossing change between halves */
        int h = n / 2, z1 = 0, z2 = 0;
        double m1 = cs[h - 1] / h, m2 = (tot - cs[h - 1]) / (n - h);
        for (int j = 0; j + 1 < h; j++) if ((s[j] - m1) * (s[j + 1] - m1) < 0) z1++;
        for (int j = h; j + 1 < n; j++) if ((s[j] - m2) * (s[j + 1] - m2) < 0) z2++;
        double f[4] = {f0, f1, fabs((double)(z1 - z2)), 0.0};
        double f3 = 0.0;
        for (int j = 0; j + 1 < n; j++) {
            double r = fabs(s[j + 1] - s[j]);
            if (r > f3) f3 = r;
        }
        f[3] = f3;
        double sc = bias;
        for (int j = 0; j < nf && j < 4; j++) sc += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = sc >= thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```