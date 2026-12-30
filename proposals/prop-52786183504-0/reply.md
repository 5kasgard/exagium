```hypothesis
Family: label-statlog. Logistic regression on 10 hand-crafted time-series statistics (mean, std, min, max, autocorrelations at lags 1/2/4, mean/max absolute first difference, mean absolute second difference). Anomalies are rare (10%) and manifest as spikes, level shifts, or frequency changes in noisy sinusoids; these distort temporal structure more than marginal byte distributions. A linear model on raw bytes (label-linear) cannot capture such nonlinear temporal deviations, while the chosen statistics directly measure them. If dev accuracy does not exceed label-linear, either the raw bytes are already linearly separable or the statistics miss the relevant anomaly signatures.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
N_FEATURES = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float64)
    feats = np.zeros((n, N_FEATURES), dtype=np.float64)
    feats[:,0] = Xf.mean(axis=1)
    feats[:,1] = Xf.std(axis=1, ddof=0)
    feats[:,2] = Xf.max(axis=1)
    feats[:,3] = Xf.min(axis=1)
    for i in range(n):
        x = Xf[i]
        mu = feats[i,0]
        var = feats[i,1] ** 2
        if var == 0:
            feats[i,4] = feats[i,5] = feats[i,6] = 0.0
        else:
            feats[i,4] = np.sum((x[:-1] - mu) * (x[1:] - mu)) / (63 * var)
            feats[i,5] = np.sum((x[:-2] - mu) * (x[2:] - mu)) / (62 * var)
            feats[i,6] = np.sum((x[:-4] - mu) * (x[4:] - mu)) / (60 * var)
        diff1 = np.abs(x[1:] - x[:-1])
        feats[i,7] = diff1.mean()
        feats[i,8] = diff1.max()
        diff2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2])
        feats[i,9] = diff2.mean()
    return feats

def logistic_loss_grad(X, y, w, b, L2):
    n = X.shape[0]
    z = X @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    diff = p - y
    grad_w = (X.T @ diff) / n + L2 * w
    grad_b = diff.mean()
    return grad_w, grad_b

def accuracy(X, y, w, b):
    z = X @ w + b
    pred = (z > 0).astype(np.int64)
    return (pred == y).mean()

def train_logistic(X, y, L2, lr, epochs, rng):
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    v_w = np.zeros(d, dtype=np.float64)
    v_b = 0.0
    momentum = 0.9
    for _ in range(epochs):
        grad_w, grad_b = logistic_loss_grad(X, y, w, b, L2)
        v_w = momentum * v_w + (1 - momentum) * grad_w
        v_b = momentum * v_b + (1 - momentum) * grad_b
        w -= lr * v_w
        b -= lr * v_b
    return w, b

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == 4000

    feats_all = compute_features(X_bytes)

    split = n - n // 5
    X_train, X_val = feats_all[:split], feats_all[split:]
    y_train, y_val = y[:split], y[split:]

    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0, ddof=0)
    feat_std[feat_std == 0] = 1.0
    X_train_std = (X_train - feat_mean) / feat_std
    X_val_std = (X_val - feat_mean) / feat_std

    L2_grid = [1e-4, 1e-3, 1e-2, 1e-1]
    lr_grid = [0.01, 0.03, 0.1]
    epochs_tune = 200
    best_acc = -1
    best_L2 = L2_grid[0]
    best_lr = lr_grid[0]
    rng = np.random.default_rng(SEED)

    for L2 in L2_grid:
        for lr in lr_grid:
            w, b = train_logistic(X_train_std, y_train, L2, lr, epochs_tune, rng)
            acc = accuracy(X_val_std, y_val, w, b)
            if acc > best_acc:
                best_acc = acc
                best_L2 = L2
                best_lr = lr

    feat_mean_all = feats_all.mean(axis=0)
    feat_std_all = feats_all.std(axis=0, ddof=0)
    feat_std_all[feat_std_all == 0] = 1.0
    feats_all_std = (feats_all - feat_mean_all) / feat_std_all

    epochs_final = 500
    w_final, b_final = train_logistic(feats_all_std, y, best_L2, best_lr, epochs_final, rng)

    out = struct.pack("<2i", 0x53544154, N_FEATURES)
    out += feat_mean_all.astype(np.float32).tobytes()
    out += feat_std_all.astype(np.float32).tobytes()
    out += w_final.astype(np.float32).tobytes()
    out += struct.pack("<f", b_final)
    open(weights_out, "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 + 4*4*10 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1];
    if (nfeat != 10) { fprintf(stderr, "bad nfeat\n"); return 3; }
    if (nw != 8 + 10*4*3 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *feat_mean = (float *)(wb + 8);
    float *feat_std = feat_mean + 10;
    float *weights = feat_std + 10;
    float bias = *(float *)(weights + 10);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += xi[j];
        double mean = sum / 64.0;
        double var = 0.0;
        for (int j = 0; j < 64; j++) { double d = xi[j] - mean; var += d*d; }
        var /= 64.0;
        double std = sqrt(var);
        double maxv = xi[0], minv = xi[0];
        for (int j = 1; j < 64; j++) { if (xi[j] > maxv) maxv = xi[j]; if (xi[j] < minv) minv = xi[j]; }
        double ac1 = 0.0, ac2 = 0.0, ac4 = 0.0;
        if (var > 0) {
            for (int j = 0; j < 63; j++) ac1 += (xi[j] - mean) * (xi[j+1] - mean);
            ac1 /= (63 * var);
            for (int j = 0; j < 62; j++) ac2 += (xi[j] - mean) * (xi[j+2] - mean);
            ac2 /= (62 * var);
            for (int j = 0; j < 60; j++) ac4 += (xi[j] - mean) * (xi[j+4] - mean);
            ac4 /= (60 * var);
        }
        double mad1 = 0.0, maxd1 = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = fabs(xi[j+1] - xi[j]);
            mad1 += d;
            if (d > maxd1) maxd1 = d;
        }
        mad1 /= 63.0;
        double mad2 = 0.0;
        for (int j = 0; j < 62; j++) {
            double d = fabs(xi[j+2] - 2*xi[j+1] + xi[j]);
            mad2 += d;
        }
        mad2 /= 62.0;

        double feats[10] = {mean, std, maxv, minv, ac1, ac2, ac4, mad1, maxd1, mad2};
        double score = bias;
        for (int f = 0; f < 10; f++) {
            double val = (feats[f] - feat_mean[f]) / feat_std[f];
            score += val * weights[f];
        }
        out_byte = (score > 0.0) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```