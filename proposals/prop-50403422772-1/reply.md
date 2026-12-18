```hypothesis
Family: label-anomfeat (statistical feature extraction + logistic regression).
Why: The anomalies (spikes, level shifts, frequency changes) in noisy sinusoids are more detectable via summary statistics (mean, variance, max diff, autocorrelation) than raw bytes. A linear model on 10 handcrafted features should capture these patterns with far fewer parameters and lower inference cost than label-linear's 64-byte table lookup. If dev accuracy does not exceed label-linear, the features are insufficient or the linear model is too weak.
```

```python
"""label-anomfeat: statistical features + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
EPOCHS = 100
BATCH = 64
VAL_FRACTION = 0.2

MAGIC = 0x414E4F4D  # 'ANOM' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (N, 64) uint8 -> (N, 10) float64
    N = X.shape[0]
    f = np.zeros((N, 10), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max
    f[:, 2] = x.max(axis=1)
    # 3: min
    f[:, 3] = x.min(axis=1)
    # 4: range
    f[:, 4] = f[:, 2] - f[:, 3]
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (N, 63)
    # 5: mean absolute diff
    f[:, 5] = np.abs(diff).mean(axis=1)
    # 6: std of diff
    f[:, 6] = diff.std(axis=1)
    # 7: max absolute diff
    f[:, 7] = np.abs(diff).max(axis=1)
    # 8: autocorrelation at lag 1
    x_lag1 = x[:, :-1]
    x_lag0 = x[:, 1:]
    mu1 = x_lag1.mean(axis=1)
    mu0 = x_lag0.mean(axis=1)
    std1 = x_lag1.std(axis=1)
    std0 = x_lag0.std(axis=1)
    cov = ((x_lag1 - mu1[:, None]) * (x_lag0 - mu0[:, None])).mean(axis=1)
    f[:, 8] = cov / (std1 * std0 + 1e-12)
    # 9: zero crossing count (after subtracting mean)
    x_centered = x - f[:, 0:1]
    signs = np.sign(x_centered)
    # ignore zeros
    signs[signs == 0] = 1
    crossings = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    f[:, 9] = crossings
    return f


def softmax_logits(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def train_logreg(Z, y, C, lr, l2, epochs, batch, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            p = softmax_logits(logits)
            p[np.arange(len(yy)), yy] -= 1.0
            g = (p / len(yy)).astype(np.float32)
            gradW = z.T @ g + l2 * W
            gradb = g.sum(axis=0)
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * gradW
            vW = beta2 * vW + (1 - beta2) * gradW * gradW
            mb = beta1 * mb + (1 - beta1) * gradb
            vb = beta2 * vb + (1 - beta2) * gradb * gradb
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # feature extraction
    F = extract_features(X)  # (N, 10)
    n = F.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # compute feature stats on train split only
    f_mean = F[train_idx].mean(axis=0)
    f_std = F[train_idx].std(axis=0)
    f_std[f_std == 0] = 1.0

    Z_train = ((F[train_idx] - f_mean) / f_std).astype(np.float32)
    Z_val = ((F[val_idx] - f_mean) / f_std).astype(np.float32)
    y_train = y[train_idx]
    y_val = y[val_idx]

    best_acc = -1.0
    best_W = best_b = None
    best_lr = best_l2 = None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_train, y_train, C, lr, l2, EPOCHS, BATCH, rng)
            acc = accuracy(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_W, best_b = W.copy(), b.copy()
                best_lr, best_l2 = lr, l2

    # retrain on full data with best hyperparameters
    Z_full = ((F - f_mean) / f_std).astype(np.float32)
    best_W, best_b = train_logreg(Z_full, y, C, best_lr, best_l2, EPOCHS, BATCH, rng)

    # save weights.bin
    # format: magic (int32), num_features (int32), C (int32),
    # f_mean[10] (float32), f_std[10] (float32),
    # W[10*2] (float32, row-major), b[2] (float32)
    out = struct.pack("<3i", MAGIC, 10, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hdr + 3);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;          // F * C
    const float *b      = W + (long)F * C;    // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], zfeat[10], logits[2];
    unsigned char rec[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute features */
        double sum = 0.0, sum2 = 0.0;
        double minv = 255.0, maxv = 0.0;
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum += v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        double mean = sum / 64.0;
        for (int j = 0; j < 64; j++) {
            double d = xi[j] - mean;
            sum2 += d * d;
        }
        double std = sqrt(sum2 / 64.0);
        double range = maxv - minv;

        double mad = 0.0, sum_diff = 0.0, sum_diff2 = 0.0, max_abs_diff = 0.0;
        double prev = xi[0];
        for (int j = 1; j < 64; j++) {
            double diff = xi[j] - prev;
            double ad = fabs(diff);
            mad += ad;
            sum_diff += diff;
            sum_diff2 += diff * diff;
            if (ad > max_abs_diff) max_abs_diff = ad;
            prev = xi[j];
        }
        mad /= 63.0;
        double std_diff = sqrt(sum_diff2 / 63.0 - (sum_diff / 63.0) * (sum_diff / 63.0));

        /* autocorrelation lag 1 */
        double mu1 = 0.0, mu0 = 0.0, var1 = 0.0, var0 = 0.0, cov = 0.0;
        for (int j = 0; j < 63; j++) {
            mu1 += xi[j];
            mu0 += xi[j + 1];
        }
        mu1 /= 63.0; mu0 /= 63.0;
        for (int j = 0; j < 63; j++) {
            double d1 = xi[j] - mu1;
            double d0 = xi[j + 1] - mu0;
            var1 += d1 * d1;
            var0 += d0 * d0;
            cov += d1 * d0;
        }
        var1 /= 63.0; var0 /= 63.0; cov /= 63.0;
        double acf1 = cov / (sqrt(var1) * sqrt(var0) + 1e-12);

        /* zero crossings */
        int crossings = 0;
        double prev_centered = xi[0] - mean;
        double prev_sign = (prev_centered >= 0) ? 1.0 : -1.0;
        for (int j = 1; j < 64; j++) {
            double centered = xi[j] - mean;
            double sign = (centered >= 0) ? 1.0 : -1.0;
            if (sign != prev_sign) crossings++;
            prev_sign = sign;
        }

        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = range;
        feat[5] = mad;
        feat[6] = std_diff;
        feat[7] = max_abs_diff;
        feat[8] = acf1;
        feat[9] = crossings;

        /* normalize */
        for (int f = 0; f < F; f++) {
            zfeat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        /* logits */
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < F; f++) {
            for (int c = 0; c < C; c++) {
                logits[c] += zfeat[f] * W[(long)f * C + c];
            }
        }

        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        rec[0] = best;
        put_rec(stdout, rec, 1);
    }
    return 0;
}
```