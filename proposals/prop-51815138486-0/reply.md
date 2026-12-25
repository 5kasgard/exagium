```hypothesis
Family: label-resid (trend-residual feature logistic model). Each 64-byte window is decoded to floats
(y = b*8/255 - 4); a per-window least-squares linear trend is removed, and the model uses the residual
r and its second difference d2: global std(r), max|r|, max|d2|, plus per-quarter-window mean(r),
RMS(d2), max|r| — 15 features standardized and fed to a class-weighted logistic regression.
Rationale: normal windows are smooth noisy sinusoids, so after detrending r and d2 are small and
stationary; spikes blow up max|d2|, level shifts blow up per-segment mean(r)/max|r|, and frequency
changes raise per-segment RMS(d2). Handcrafted, cheap features + linear head should beat raw-byte
linear (which must learn sinusoid shape from scratch) at ~15 floats/item inference cost, far below
any table/MLP family. Failure signature: if dev accuracy of label-resid does not exceed label-linear's
(nor match it at clearly lower ns/item), the residual features are not capturing the injected anomaly
types and the family should be dropped.
```

```python
"""label-resid: trend-residual features + class-weighted logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (after decoding y = b*8/255 - 4 and removing a per-window least-squares linear trend r):
  std(r), max|r|, max|second difference of r|;
  per quarter window (4x16 samples): mean(r), RMS(second difference inside segment), max|r|.  => 15 feats.
Weights: int32 magic 0x52455331, int32 nfeat; float32 mu[nf], invsd[nf], w[nf], b, thr_logit."""
import json, math, struct, sys

import numpy as np

SEED = 1
NF = 15
ITERS = 4000
LR = 0.05
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = y.shape[0]
    t = np.arange(y.shape[1], dtype=np.float64)
    tm = t - t.mean()
    tv = (tm * tm).sum()
    slope = (y * tm).sum(1) / tv
    r = y - y.mean(1)[:, None] - slope[:, None] * tm
    d2 = r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]
    F = np.empty((n, NF))
    F[:, 0] = r.std(1)
    F[:, 1] = np.abs(r).max(1)
    F[:, 2] = np.abs(d2).max(1)
    for s in range(4):
        rs = r[:, s * 16:(s + 1) * 16]
        d2s = d2[:, s * 16:s * 16 + 14]
        F[:, 3 + 3 * s] = rs.mean(1)
        F[:, 4 + 3 * s] = np.sqrt((d2s * d2s).mean(1))
        F[:, 5 + 3 * s] = np.abs(rs).max(1)
    return F


def fit(F, yb, seed):
    n, k = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    npos = max(1, int((yb == 1).sum()))
    nneg = max(1, int((yb == 0).sum()))
    sw = np.where(yb == 1, n / (2.0 * npos), n / (2.0 * nneg))
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, k)
    b = 0.0
    m = np.zeros(k); v = np.zeros(k); mb = vb = 0.0
    for it in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - yb) * sw / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    cut = n - n // 5  # tuning split: last 20% of train.in, file order
    # threshold picked on tuning split with a model trained on the first 80% only
    muA, sdA, wA, bA = fit(features(X[:cut]), y[:cut].astype(np.float64), SEED)
    FA = (features(X[cut:]) - muA) / sdA
    sc = FA @ wA + bA
    best_t, best_acc = 0.0, -1.0
    for p in np.arange(0.30, 0.71, 0.05):
        pred = (sc > math.log(p / (1.0 - p))).astype(np.int64)
        acc = (pred == y[cut:]).mean()
        if acc > best_acc:
            best_acc, best_t = acc, math.log(p / (1.0 - p))
    thr = best_t
    # final model on all of train
    mu, sd, w, b = fit(features(X), y.astype(np.float64), SEED)
    out = struct.pack("<2i", 0x52455331, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each; writes N one-byte class labels. Weights format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 15

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double feat[NF];

static void compute_features(const unsigned char *xi, int d) {
    double y[64], r[64];
    double tm[64], tmsum = 0.0, tv = 0.0, ysum = 0.0;
    for (int i = 0; i < d; i++) {
        y[i] = xi[i] * (8.0 / 255.0) - 4.0;
        tm[i] = i - (d - 1) / 2.0;
        tmsum += tm[i] * tm[i];
        ysum += y[i];
    }
    double ymean = ysum / d, slope = 0.0;
    for (int i = 0; i < d; i++) slope += y[i] * tm[i];
    slope /= tmsum;
    double rsum = 0.0, r2sum = 0.0, amax = 0.0, d2max = 0.0;
    for (int i = 0; i < d; i++) {
        r[i] = y[i] - ymean - slope * tm[i];
        rsum += r[i]; r2sum += r[i] * r[i];
        if (fabs(r[i]) > amax) amax = fabs(r[i]);
    }
    for (int i = 1; i + 1 < d; i++) {
        double v = r[i + 1] - 2.0 * r[i] + r[i - 1];
        if (fabs(v) > d2max) d2max = fabs(v);
    }
    double rmean = rsum / d;
    feat[0] = sqrt(r2sum / d - rmean * rmean > 0 ? r2sum / d - rmean * rmean : 0);
    feat[1] = amax;
    feat[2] = d2max;
    int seg = d / 4;
    for (int s = 0; s < 4; s++) {
        double ssum = 0.0, ssq = 0.0, smax = 0.0, dsq = 0.0;
        int cnt = 0;
        for (int i = s * seg; i < (s + 1) * seg; i++) {
            ssum += r[i]; ssq += r[i] * r[i];
            if (fabs(r[i]) > smax) smax = fabs(r[i]);
        }
        for (int i = s * seg; i + 2 < (s + 1) * seg; i++) {
            double v = r[i + 1] - 2.0 * r[i] + r[i - 1];
            dsq += v * v; cnt++;
        }
        double sm = ssum / seg;
        feat[3 + 3 * s] = sm;
        feat[4 + 3 * s] = cnt ? sqrt(dsq / cnt) : 0.0;
        feat[5 + 3 * s] = smax;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x52455331 || nf != NF || nw != 8 + 4L * (3 * NF + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + NF, *w = sd + NF;
    float bias, thr;
    memcpy(&bias, w + NF, 4); memcpy(&thr, w + NF + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *xi = x + pos + 4; pos += 4 + k;
        int d = 64; /* fixed window size of this task's card */
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * (float)((feat[j] - mu[j]) * sd[j] ? (feat[j] - mu[j]) / sd[j] : 0.0);
        unsigned char out = (s > (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```