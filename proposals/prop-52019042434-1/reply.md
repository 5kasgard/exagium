```hypothesis
Family: stat-linear (handcrafted window statistics + logistic regression, tuned threshold).
Anomaly types here are exactly what simple statistics catch: a +−8sd spike dominates max|y|
and max second difference; a +6sd level shift maximizes the best split-point mean difference;
a frequency change maximizes normalized high-frequency energy (mean d1^2 / var) and lowers
lag-1 autocorrelation. A 12-feature logistic model should beat label-linear, which must learn
per-byte tables from only 4000 examples of 64-dim data (much worse sample efficiency), while
costing far less per item (one O(64) pass, no 64x256 table lookups). Failure mode: if
anomalies are subtler than the generator suggests (e.g. smooth, low-amplitude shifts that
split-scan at s in 8..56 misses), dev accuracy will fall to/below the ~0.895 majority floor
margin of label-linear; then this family does not work.
```

```python
"""stat-linear: handcrafted anomaly statistics + logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on y = b/255*8-4): mean, sd, max|y|, max|d1|, mean|d1|, max|d2|, best split mean-diff,
lag-1 autocorr, fraction |y|>2.5, range, skewness, mean d1^2/var. Class-weighted logistic (Adam,
full batch), L2. Decision threshold tuned on the last 20% of train.in (file order).
Weights: int32 magic 0x53544C31, int32 F, int32 d; float32 mu[F], invsd[F], w[F], b, thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x53544C31
SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = Y.shape
    d1 = np.diff(Y, axis=1)
    d2 = np.diff(Y, 2, axis=1)
    mu = Y.mean(1, keepdims=True)
    var = Y.var(1, keepdims=True) + 1e-9
    sd = np.sqrt(var)
    zc = Y - mu
    F = [mu[:, 0], sd[:, 0], np.abs(Y).max(1), np.abs(d1).max(1), np.abs(d1).mean(1),
         np.abs(d2).max(1)]
    best = np.zeros(n)
    c1 = np.cumsum(Y, axis=1)
    tot = c1[:, -1]
    for s in range(8, d - 8):
        m1 = c1[:, s - 1] / s
        m2 = (tot - c1[:, s - 1]) / (d - s)
        np.maximum(best, np.abs(m1 - m2), out=best)
    F.append(best)
    F.append((zc[:, :-1] * zc[:, 1:]).mean(1) / var[:, 0])
    F.append((np.abs(Y) > 2.5).mean(1))
    F.append(Y.max(1) - Y.min(1))
    F.append((zc ** 3).mean(1) / sd[:, 0] ** 3)
    F.append((d1 ** 2).mean(1) / var[:, 0])
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    d = len(records(sys.argv[2])[0])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0); sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n1 = max(int((y == 1).sum()), 1)
    n0 = max(int((y == 0).sum()), 1)
    cw = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))[:, None]
    w = np.zeros((Z.shape[1], 1)); b = 0.0
    m = [np.zeros_like(w), np.zeros(1)]; v = [np.zeros_like(w), np.zeros(1)]
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (cw * (p - y[:, None])) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum(0)[None, :]
        for i, gr in enumerate((gw, gb)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            mh = m[i] / (1 - 0.9 ** t); vh = v[i] / (1 - 0.999 ** t)
            if i == 0:
                w -= LR * mh / (np.sqrt(vh) + 1e-8)
            else:
                b -= LR * mh[0, 0] / (np.sqrt(vh[0, 0]) + 1e-8)
    # threshold tuning: last 20% of train records (file order)
    ts = int(n * 0.8)
    scores = (Z @ w + b).ravel()
    ty = y[ts:]
    order = np.argsort(scores[ts], kind="stable")
    ss = scores[ts][order]
    cands = np.concatenate(([-1e30], ss))
    best_acc, best_thr = -1.0, -1e30
    for thr in cands:
        pred = (scores[ts] > thr).astype(np.int64)
        acc = float((pred == ty).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<3i", MAGIC, Z.shape[1], d)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += w.ravel().astype("<f4").tobytes()
    out += struct.pack("<2f", float(b), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-linear: ./infer weights.bin in.rec N
 * Header: int32 magic 0x53544C31, int32 F, int32 d; then float32 mu[F], invsd[F], w[F], b, thr.
 * score = b + sum_f w_f * (feat_f - mu_f) * invsd_f; output 1 if score > thr else 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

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
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x4C || wb[2] != 0x54 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t d = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F < 1 || F > MAXF || d < 17 || nw != 12 + 4L * (3 * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *invsd = mu + F, *w = invsd + F;
    float b = w[F], thr = w[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[MAXF];
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double y[512];
        if (d > 512) { fprintf(stderr, "too long\n"); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { y[j] = xi[j] / 255.0 * 8.0 - 4.0; mean += y[j]; }
        mean /= d;
        double var = 0.0, maxabs = 0.0, mind = 1e30, maxd = -1e30;
        for (int j = 0; j < d; j++) {
            double t = y[j] - mean; var += t * t;
            if (fabs(y[j]) > maxabs) maxabs = fabs(y[j]);
            if (y[j] < mind) mind = y[j];
            if (y[j] > maxd) maxd = y[j];
        }
        var /= d; double sd = sqrt(var) + 1e-9;
        double maxd1 = 0.0, meand1 = 0.0, maxd2 = 0.0, s2 = 0.0, lag = 0.0;
        double hi = 0.0, frac = 0.0, skew = 0.0;
        for (int j = 0; j < d - 1; j++) {
            double a1 = y[j + 1] - y[j];
            if (fabs(a1) > maxd1) maxd1 = fabs(a1);
            meand1 += fabs(a1); hi += a1 * a1;
            if (j < d - 2) {
                double a2 = y[j + 2] - 2.0 * y[j + 1] + y[j];
                if (fabs(a2) > maxd2) maxd2 = fabs(a2);
            }
            if (j > 0) lag += (y[j] - mean) * (y[j + 1] - mean);
        }
        meand1 /= (d - 1); hi /= (d - 1); lag /= (d - 1);
        for (int j = 0; j < d; j++) {
            double z = (y[j] - mean) / sd;
            skew += z * z * z;
            if (fabs(y[j]) > 2.5) frac += 1.0;
        }
        skew /= d; frac /= d;
        double csum = 0.0, best = 0.0, tot = 0.0;
        for (int j = 0; j < d; j++) tot += y[j];
        for (int s = 8; s < d - 8; s++) {
            csum += y[s - 1];
            double m1 = csum / s, m2 = (tot - csum) / (d - s);
            double v = fabs(m1 - m2);
            if (v > best) best = v;
        }
        feat[0] = (float)mean; feat[1] = (float)sd; feat[2] = (float)maxabs;
        feat[3] = (float)maxd1; feat[4] = (float)meand1; feat[5] = (float)maxd2;
        feat[6] = (float)best; feat[7] = (float)(lag / (var + 1e-9));
        feat[8] = (float)frac; feat[9] = (float)(maxd - mind);
        feat[10] = (float)skew; feat[11] = (float)(hi / (var + 1e-9));
        double sc = b;
        for (int f = 0; f < F; f++) sc += (double)w[f] * ((double)feat[f] - (double)mu[f]) * (double)invsd[f];
        out[0] = sc > (double)thr ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```