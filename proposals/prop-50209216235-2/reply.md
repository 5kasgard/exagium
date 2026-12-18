```hypothesis
We propose a time-series feature extraction + logistic regression family (label-tsfeat). The injected anomalies (spike, level shift, frequency change) manifest in statistical features (mean, variance, differences, autocorrelation) that a linear model can separate. This should beat raw-byte linear models by capturing temporal structure with far fewer parameters and lower inference cost. If it fails to beat label-linear, the raw bytes already contain sufficient linear separability or our handcrafted features are insufficient.
```
```python
"""Time-series feature extraction + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Features: mean, std, range, mean|Δ|, max|Δ|, mean|Δ²|, autocorr lag1-3, energy Δ², zero-crossing rate.
Linear model with L2 regularization; hyperparameter C chosen on last 20% of train.in (file order)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]  # inverse regularization strength


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float64)
    feats = np.zeros((n, 11), dtype=np.float64)
    for i in range(n):
        xi = x[i]
        # 1: mean
        mu = xi.mean()
        feats[i, 0] = mu
        # 2: std (population)
        sigma = xi.std()
        feats[i, 1] = sigma
        # 3: range
        feats[i, 2] = xi.max() - xi.min()
        # first differences
        d1 = xi[1:] - xi[:-1]  # 63
        ad1 = np.abs(d1)
        # 4: mean |Δ|
        feats[i, 3] = ad1.mean()
        # 5: max |Δ|
        feats[i, 4] = ad1.max()
        # second differences
        d2 = xi[2:] - 2*xi[1:-1] + xi[:-2]  # 62
        ad2 = np.abs(d2)
        # 6: mean |Δ²|
        feats[i, 5] = ad2.mean()
        # autocorrelations
        xc = xi - mu
        var = (xc**2).sum()
        if var > 0:
            for lag, idx in enumerate([6, 7, 8], 1):
                cov = (xc[:-lag] * xc[lag:]).sum()
                feats[i, idx] = cov / var
        else:
            feats[i, 6:9] = 0.0
        # 10: energy of first differences (mean squared)
        feats[i, 9] = (d1**2).mean()
        # 11: zero-crossing rate of first differences
        zc = ((d1[:-1] * d1[1:]) < 0).sum()
        feats[i, 10] = zc / (len(d1) - 1)
    return feats.astype(np.float32)


def softmax_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch


def train_logistic(X, y, C, epochs, rng):
    n, d = X.shape
    C_cls = 2
    W = (rng.uniform(-1, 1, (d, C_cls)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C_cls, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)  # (batch, C)
            grad_W = xb.T @ g + (1.0 / C) * W
            grad_b = g.sum(axis=0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(X, y, W, b):
    logits = X @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # split: last 20% for validation (file order)
    val_start = int(n * 0.8)
    X_train_raw, X_val_raw = X_raw[:val_start], X_raw[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]

    # extract features
    F_train = extract_features(X_train_raw)
    F_val = extract_features(X_val_raw)
    # normalize using train stats
    mean = F_train.mean(axis=0)
    std = F_train.std(axis=0)
    std[std == 0] = 1.0
    F_train_n = (F_train - mean) / std
    F_val_n = (F_val - mean) / std

    rng = np.random.default_rng(SEED)
    best_C = 1.0
    best_acc = -1.0
    for C in C_GRID:
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train)))
        W, b = train_logistic(F_train_n, y_train, C, epochs, rng)
        acc = accuracy(F_val_n, y_val, W, b)
        if acc > best_acc:
            best_acc = acc
            best_C = C
            best_W, best_b = W.copy(), b.copy()

    # retrain on all data with best_C
    F_all = extract_features(X_raw)
    F_all_n = (F_all - mean) / std
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    W, b = train_logistic(F_all_n, y, best_C, epochs, rng)

    # write weights.bin
    # magic: 0x5453464C ("TSFL")
    num_feats = F_train.shape[1]
    num_cls = 2
    out = struct.pack("<3i", 0x5453464C, num_feats, num_cls)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # (num_feats, num_cls) row-major
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Time-series feature extraction + logistic regression inference.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x5453464C, int32 num_feats, int32 num_cls,
 * float32 mean[num_feats], float32 std[num_feats],
 * float32 W[num_feats*num_cls] (row-major), float32 b[num_cls]. */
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

static void compute_features(const unsigned char *x, float *feat) {
    double xi[64];
    for (int i = 0; i < 64; i++) xi[i] = (double)x[i];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) sum += xi[i];
    double mu = sum / 64.0;
    feat[0] = (float)mu;

    double var = 0.0;
    double maxv = xi[0], minv = xi[0];
    for (int i = 0; i < 64; i++) {
        double d = xi[i] - mu;
        var += d * d;
        if (xi[i] > maxv) maxv = xi[i];
        if (xi[i] < minv) minv = xi[i];
    }
    double sigma = sqrt(var / 64.0);
    feat[1] = (float)sigma;
    feat[2] = (float)(maxv - minv);

    double d1[63];
    double abs_d1_sum = 0.0, max_abs_d1 = 0.0;
    for (int i = 0; i < 63; i++) {
        d1[i] = xi[i+1] - xi[i];
        double ad = fabs(d1[i]);
        abs_d1_sum += ad;
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    feat[3] = (float)(abs_d1_sum / 63.0);
    feat[4] = (float)max_abs_d1;

    double d2[62];
    double abs_d2_sum = 0.0;
    for (int i = 0; i < 62; i++) {
        d2[i] = xi[i+2] - 2.0*xi[i+1] + xi[i];
        abs_d2_sum += fabs(d2[i]);
    }
    feat[5] = (float)(abs_d2_sum / 62.0);

    double xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xi[i] - mu;
    double var_sum = 0.0;
    for (int i = 0; i < 64; i++) var_sum += xc[i] * xc[i];
    for (int lag = 1; lag <= 3; lag++) {
        double cov = 0.0;
        for (int i = 0; i < 64 - lag; i++) cov += xc[i] * xc[i+lag];
        feat[5+lag] = (var_sum > 0.0) ? (float)(cov / var_sum) : 0.0f;
    }

    double energy = 0.0;
    for (int i = 0; i < 63; i++) energy += d1[i] * d1[i];
    feat[9] = (float)(energy / 63.0);

    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0) zc++;
    feat[10] = (float)zc / 62.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x5453464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_feats = hdr[1], num_cls = hdr[2];
    if (num_cls != 2 || num_feats != 11) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    size_t expected = 12 + 4 * num_feats * 2 + 4 * num_feats * num_cls + 4 * num_cls;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hdr + 3);
    const float *std = mean + num_feats;
    const float *W = std + num_feats;
    const float *b = W + (size_t)num_feats * num_cls;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < 2; c++) {
            double acc = b[c];
            for (int f = 0; f < num_feats; f++) {
                double nf = (feat[f] - mean[f]) / std[f];
                acc += nf * W[f * 2 + c];
            }
            scores[c] = (float)acc;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```