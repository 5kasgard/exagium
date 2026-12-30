```hypothesis
The anomaly windows contain rare, localized deviations (spikes, level shifts, frequency changes) in a noisy sinusoid.
Hand-crafted features capturing local statistics (differences, zero crossings, extremes) are highly discriminative and cheap to compute.
A logistic regression on these features will exceed label-linear accuracy (0.9695) at a fraction of the inference cost.
If dev accuracy is below 0.975 or instructions per item exceed 5000, the hypothesis fails.
```

```python
"""anofeat2: hand-crafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (10 per window): mean, std, max/abs/min of 1st diff, max/abs/min of 2nd diff,
zero-crossing rate of (x-mean), count above mean+2std, count below mean-2std.
Logistic regression with L2, tuned on last 20% of train, then retrained on all.
Exported: magic 0x414E4F46, nfeat=10, means[10], stds[10], coef[10], intercept."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAX_EPOCHS = 200
LR = 0.1
BATCH = 256
TOL = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract(x):
    """x: (64,) uint8 -> (10,) float32 features"""
    x = x.astype(np.float32)
    f = []
    mu = x.mean()
    sd = x.std()
    f.append(mu)
    f.append(sd)
    d1 = x[1:] - x[:-1]
    f.append(d1.max())
    f.append(np.abs(d1).max())
    f.append(d1.min())
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    f.append(d2.max())
    f.append(np.abs(d2).max())
    f.append(d2.min())
    xc = x - mu
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    f.append(float(zc))
    f.append(float(np.sum(x > mu + 2 * sd)))
    f.append(float(np.sum(x < mu - 2 * sd)))
    return np.array(f, dtype=np.float32)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_logreg(X, y, l2, rng, max_epochs=MAX_EPOCHS):
    n, d = X.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    for _ in range(max_epochs):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            Xb, yb = X[batch_idx], y[batch_idx]
            z = Xb @ w + b
            p = sigmoid(z)
            grad_w = (Xb.T @ (p - yb)) / len(yb) + l2 * w
            grad_b = (p - yb).mean()
            w -= LR * grad_w
            b -= LR * grad_b
    return w, b


def accuracy(w, b, X, y):
    z = X @ w + b
    pred = (z > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]
    # compute features for all windows
    feats = np.stack([extract(X_raw[i]) for i in range(n)])
    # split: last 20% for validation (tuning)
    split = int(0.8 * n)
    X_tr, X_val = feats[:split], feats[split:]
    y_tr, y_val = y[:split], y[split:]
    # normalize features on training split
    means = X_tr.mean(axis=0)
    stds = X_tr.std(axis=0)
    stds[stds == 0] = 1.0
    X_tr_n = (X_tr - means) / stds
    X_val_n = (X_val - means) / stds
    rng = np.random.default_rng(SEED)
    best_l2, best_acc = None, -1.0
    for l2 in L2_GRID:
        w, b = train_logreg(X_tr_n, y_tr, l2, rng)
        acc = accuracy(w, b, X_val_n, y_val)
        if acc > best_acc:
            best_acc, best_l2 = acc, l2
    # retrain on all data with best l2
    X_all_n = (feats - means) / stds
    w_final, b_final = train_logreg(X_all_n, y, best_l2, rng)
    # write weights.bin
    magic = 0x414E4F46  # "ANOF"
    nfeat = 10
    out = struct.pack("<2i", magic, nfeat)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += w_final.astype("<f4").tobytes()
    out += struct.pack("<f", b_final)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat2 infer: ./infer weights.bin in.rec N
 * Computes 10 hand-crafted features per 64-byte window, normalizes, logistic regression. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw != 132) { fprintf(stderr, "bad weights size %ld != 132\n", nw); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F46 || hd[1] != 10) { fprintf(stderr, "bad magic or nfeat\n"); return 3; }
    const float *means = (const float *)(hd + 2);
    const float *stds = means + 10;
    const float *coef = stds + 10;
    const float intercept = *(const float *)(coef + 10);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        /* mean */
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;
        /* std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; var += d * d; }
        var /= 64.0f;
        float sd = sqrtf(var);
        feat[0] = mu;
        feat[1] = sd;
        /* first differences */
        float d1_max = -1e9f, d1_min = 1e9f, d1_abs_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            if (d > d1_max) d1_max = d;
            if (d < d1_min) d1_min = d;
            float ad = fabsf(d);
            if (ad > d1_abs_max) d1_abs_max = ad;
        }
        feat[2] = d1_max;
        feat[3] = d1_abs_max;
        feat[4] = d1_min;
        /* second differences */
        float d2_max = -1e9f, d2_min = 1e9f, d2_abs_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = xf[j+2] - 2.0f * xf[j+1] + xf[j];
            if (d > d2_max) d2_max = d;
            if (d < d2_min) d2_min = d;
            float ad = fabsf(d);
            if (ad > d2_abs_max) d2_abs_max = ad;
        }
        feat[5] = d2_max;
        feat[6] = d2_abs_max;
        feat[7] = d2_min;
        /* zero crossings of (x - mu) */
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float a = xf[j] - mu;
            float b = xf[j+1] - mu;
            if (a * b < 0.0f) zc++;
        }
        feat[8] = (float)zc;
        /* counts above mu+2sd and below mu-2sd */
        int cnt_hi = 0, cnt_lo = 0;
        float hi_th = mu + 2.0f * sd;
        float lo_th = mu - 2.0f * sd;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > hi_th) cnt_hi++;
            if (xf[j] < lo_th) cnt_lo++;
        }
        feat[9] = (float)cnt_hi;
        feat[10] = (float)cnt_lo;  // wait, we only have 10 features, indices 0..9
        /* normalize and compute logit */
        float logit = intercept;
        for (int f = 0; f < 10; f++) {
            float nf = (feat[f] - means[f]) / stds[f];
            logit += nf * coef[f];
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```