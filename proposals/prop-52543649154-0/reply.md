```hypothesis
Family: label-stats — a hand-crafted statistical-feature logistic classifier for anomaly windows.
The three anomaly types (spike, level shift, frequency change) are each captured by simple window
statistics: max z-deviation and max |first difference| for spikes, max split-point mean difference for
level shifts, lag-1 autocorrelation / second-difference energy for frequency changes. A logistic model
over ~14 standardized features, trained with class weighting for the 10% positive rate, should beat
label-linear's 64 one-hot byte tables, which must learn these statistics implicitly. Inference is O(64)
arithmetic per item — likely cheaper than 64 table lookups. Failure mode: if the dev accuracy of the
feature classifier does not exceed label-linear (or the majority floor of ~0.895), the feature set is
insufficient and the family should be dropped.
```

```python
"""label-stats: logistic regression over hand-crafted window statistics for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window: mean, std, max|z|, max|d1|, std(d1), mean|d2|, max|d2|, skew, kurtosis,
lag-1 autocorr, max split mean-diff, frac samples > 2.5 sd, max |local mean(8) - global mean|,
max |local mean(8) diff|. Standardized; weighted logistic Newton training; weights file:
int32 magic 0x31415453, int32 D; float32 mu[D], sd[D], w[D], bias, threshold."""
import json, math, struct, sys

import numpy as np

SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(np.frombuffer(data, np.uint8, k, i + 4))
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> float samples in roughly [-4, 4]
    x = (X.astype(np.float64) + 0.5) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True) + 1e-9
    z = (x - mu) / sd
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    # max |mean(left k) - mean(right k)| over all split points (level shift)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    ks = np.arange(1, d)
    left = cs[:, :-1] / ks
    right = (tot - cs[:, :-1]) / (d - ks)
    split = np.abs(left - right).max(1)
    # local means over windows of 8
    L = 8
    lm = cs[:, L - 1:] - np.concatenate([np.zeros((n, 1)), cs[:, :-L]], axis=1)
    lm = lm / L
    fz = (np.abs(z) > 2.5).mean(1)
    f = np.stack([
        mu[:, 0], sd[:, 0], np.abs(z).max(1), np.abs(d1).max(1), d1.std(1),
        np.abs(d2).mean(1), np.abs(d2).max(1),
        (z ** 3).mean(1), (z ** 4).mean(1),
        (z[:, :-1] * z[:, 1:]).mean(1), split,
        fz, np.abs(lm - mu).max(1), np.abs(np.diff(lm, axis=1)).max(1),
    ], axis=1)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.stack(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    n1 = max(int((y == 1).sum()), 1)
    cw = np.where(y == 1, (n - n1) / float(2 * n1), (n + n1) / float(2 * n))
    # weighted logistic regression, Newton iterations (deterministic)
    A = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(A.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        gw = A * (cw * (p - y))[:, None]
        g = gw.sum(0)
        Hm = (A * (cw * p * (1 - p))[:, None]).T @ A + 1e-6 * np.eye(A.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    wb, b = w[:-1], w[-1]
    # pick threshold maximizing accuracy on training set (tie -> larger threshold)
    s = Z @ wb + b
    order = np.argsort(-s)
    ys = y[order]
    best_t, best_acc = 0.5, -1.0
    cpos, cneg = 0, int((y == 0).sum())
    cands = np.unique(s)
    for t in cands:
        acc = cneg  # everything <= t predicted 0
        if acc > best_acc:
            best_acc, best_t = acc, t
        if ys[cpos] == 1:
            cpos += 1
        else:
            cneg -= 1
    out = struct.pack("<2i", 0x31415453, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += wb.astype("<f4").tobytes() + struct.pack("<2f", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stats: ./infer weights.bin in.rec N
 * Recomputes the 14 window statistics from train.py in C, standardizes, applies the linear
 * logistic model, and emits 1 if score > threshold else 0. Weights format:
 * int32 magic 0x31415453, int32 D; float32 mu[D], sd[D], w[D], bias, threshold. */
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

#define MAXD 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x53 || wb[1] != 0x54 || wb[2] != 0x41 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t D;
    memcpy(&D, wb + 4, 4);
    if (D < 1 || D > MAXD || nw != 8 + 4L * (3 * D + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + D, *w = sd + D;
    float bias, thr;
    memcpy(&bias, w + D, 4); memcpy(&thr, w + D + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D || k < 3) { fprintf(stderr, "bad item %ld (%u bytes)\n", i, k); return 3; }
        int d = (int)k;
        double xbuf[MAXD];
        double m = 0, v = 0;
        for (int j = 0; j < d; j++) { xbuf[j] = ((double)r[j] + 0.5) / 255.0 * 8.0 - 4.0; m += xbuf[j]; }
        m /= d;
        for (int j = 0; j < d; j++) v += (xbuf[j] - m) * (xbuf[j] - m);
        v /= d;
        double s = sqrt(v) + 1e-9;
        double maxz = 0, maxd1 = 0, sumd1 = 0, sumd1sq = 0, maxd2 = 0, sumad2 = 0, maxad2 = 0;
        double skew = 0, kurt = 0, ac = 0, frac = 0;
        for (int j = 0; j < d; j++) {
            double z = (xbuf[j] - m) / s, az = fabs(z);
            if (az > maxz) maxz = az;
            skew += z * z * z; kurt += z * z * z * z;
            if (z > 2.5) frac += 1.0;
            if (j > 0) {
                double d1 = xbuf[j] - xbuf[j - 1];
                if (fabs(d1) > maxd1) maxd1 = fabs(d1);
                sumd1 += d1; sumd1sq += d1 * d1;
                if (j > 1) {
                    double d2 = d1 - (xbuf[j - 1] - xbuf[j - 2]);
                    double a2 = fabs(d2);
                    if (a2 > maxd2) maxd2 = a2;
                    sumad2 += a2; if (a2 > maxad2) maxad2 = a2;
                }
            }
        }
        for (int j = 0; j + 1 < d; j++) ac += ((xbuf[j] - m) / s) * ((xbuf[j + 1] - m) / s);
        ac /= (d - 1);
        double sd1 = sqrt((sumd1sq - sumd1 * sumd1 / (d - 1)) / (d - 2) + 1e-18);
        /* max split-point mean difference */
        double cs[MAXD + 1]; cs[0] = 0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + xbuf[j];
        double tot = cs[d], split = 0;
        for (int kk = 1; kk < d; kk++) {
            double diff = fabs(cs[kk] / kk - (tot - cs[kk]) / (d - kk));
            if (diff > split) split = diff;
        }
        /* local means over windows of 8 */
        int L = 8; double maxloc = 0, maxlocdiff = 0, prev = 0;
        int nloc = d - L + 1;
        for (int kk = 0; kk < nloc; kk++) {
            double lm = (cs[kk + L] - cs[kk]) / L;
            if (fabs(lm - m) > maxloc) maxloc = fabs(lm - m);
            if (kk > 0 && fabs(lm - prev) > maxlocdiff) maxlocdiff = fabs(lm - prev);
            prev = lm;
        }
        double f[14];
        int Df = 14;
        f[0] = m; f[1] = s; f[2] = maxz; f[3] = maxd1; f[4] = sd1;
        f[5] = sumad2 / (d > 2 ? d - 2 : 1); f[6] = maxd2;
        f[7] = skew / d; f[8] = kurt / d; f[9] = ac; f[10] = split;
        f[11] = frac / d; f[12] = maxloc; f[13] = maxlocdiff;
        if (Df < D) { fprintf(stderr, "weights too wide\n"); return 3; }
        double score = bias;
        for (int j = 0; j < D; j++) score += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = score > (double)thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```