```hypothesis
We propose label-feat: a logistic regression on 194 handcrafted features (raw bytes, first/second differences, mean, variance, max absolute differences, zero-crossings). These features directly target the three anomaly types: spikes (large second differences), level shifts (large first differences, mean change), and frequency changes (zero-crossing rate, variance). The model remains a linear classifier, so inference is a few hundred multiply-adds, comparable to label-linear. If dev accuracy does not improve by at least 0.5% over label-linear, the feature set is insufficient for this task.
```
```python
"""Feature-based linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Computes 194 features per 64-byte window, normalizes per feature, trains logistic regression with Adam.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format: magic 0x46454154, n_features, mean[float32], std[float32], weight[float32], bias[float32]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
LR_CANDIDATES = [0.003, 0.01, 0.03]
L2_CANDIDATES = [1e-4, 1e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 194), dtype=np.float32)
    # raw bytes
    feats[:, :64] = X.astype(np.float32)
    # first differences (63)
    fd = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    feats[:, 64:127] = fd.astype(np.float32)
    # second differences (62)
    sd = X[:, 2:].astype(np.int16) - 2 * X[:, 1:-1].astype(np.int16) + X[:, :-2].astype(np.int16)
    feats[:, 127:189] = sd.astype(np.float32)
    # mean (1)
    mean = X.mean(axis=1, dtype=np.float32)
    feats[:, 189] = mean
    # variance (1)
    var = ((X - mean[:, None]) ** 2).mean(axis=1, dtype=np.float32)
    feats[:, 190] = var
    # max abs first diff (1)
    feats[:, 191] = np.abs(fd).max(axis=1).astype(np.float32)
    # max abs second diff (1)
    feats[:, 192] = np.abs(sd).max(axis=1).astype(np.float32)
    # zero crossings of centered signal (1)
    centered = X.astype(np.float32) - mean[:, None]
    zc = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 193] = zc
    return feats

def sigmoid(z):
    z = np.clip(z, -20, 20)
    return 1.0 / (1.0 + np.exp(-z))

def train_lr(F, y, lr, l2, epochs, rng):
    n, d = F.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = F[idx], y[idx]
            t += 1
            logits = Xb @ w + b
            p = sigmoid(logits)
            p[np.arange(len(yb)), yb] -= 1.0
            grad_w = (Xb.T @ p) / len(yb) + l2 * w
            grad_b = p.mean()
            # Adam
            m_w = 0.9 * m_w + 0.1 * grad_w
            v_w = 0.999 * v_w + 0.001 * grad_w * grad_w
            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= lr * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
    return w, b

def evaluate(F, y, w, b):
    logits = F @ w + b
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = n - n // 5
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    F_train = compute_features(X_train)
    F_val = compute_features(X_val)

    # normalize per feature using training stats
    mean = F_train.mean(axis=0).astype(np.float32)
    std = F_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    F_train_n = (F_train - mean) / std
    F_val_n = (F_val - mean) / std

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_w = None
    best_b = None
    best_lr = LR_CANDIDATES[0]
    best_l2 = L2_CANDIDATES[0]

    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            w, b = train_lr(F_train_n, y_train, lr, l2, MAX_EPOCHS, rng)
            acc = evaluate(F_val_n, y_val, w, b)
            if acc > best_acc:
                best_acc = acc
                best_w = w.copy()
                best_b = b
                best_lr = lr
                best_l2 = l2

    # retrain on all data with best hyperparameters
    F_all = compute_features(X)
    mean_all = F_all.mean(axis=0).astype(np.float32)
    std_all = F_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    F_all_n = (F_all - mean_all) / std_all
    w_final, b_final = train_lr(F_all_n, y, best_lr, best_l2, MAX_EPOCHS, rng)

    # write weights
    magic = 0x46454154  # "FEAT"
    d = F_all_n.shape[1]
    out = struct.pack("<2i", magic, d)
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += w_final.astype("<f4").tobytes()
    out += struct.pack("<f", b_final)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Feature-based linear model inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0/1).
 * Weights format: magic 0x46454154, n_features (194), mean[float32], std[float32], weight[float32], bias[float32]. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    if (d != 194) { fprintf(stderr, "unexpected n_features %d\n", d); return 3; }
    long expected = 8 + 4L * d * 3 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 8);
    const float *std = mean + d;
    const float *weight = std + d;
    const float bias = *(const float *)(weight + d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw bytes
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first differences
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)(xi[j+1] - xi[j]);
        // second differences
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)(xi[j+2] - 2*xi[j+1] + xi[j]);
        // mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean_x = sum / 64.0f;
        feat[189] = mean_x;
        // variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float diff = xi[j] - mean_x; var += diff * diff; }
        feat[190] = var / 64.0f;
        // max abs first diff
        float max_fd = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = fabsf((float)(xi[j+1] - xi[j]));
            if (diff > max_fd) max_fd = diff;
        }
        feat[191] = max_fd;
        // max abs second diff
        float max_sd = 0.0f;
        for (int j = 0; j < 62; j++) {
            float diff = fabsf((float)(xi[j+2] - 2*xi[j+1] + xi[j]));
            if (diff > max_sd) max_sd = diff;
        }
        feat[192] = max_sd;
        // zero crossings of centered signal
        int zc = 0;
        float prev = xi[0] - mean_x;
        for (int j = 1; j < 64; j++) {
            float cur = xi[j] - mean_x;
            if (prev * cur < 0) zc++;
            prev = cur;
        }
        feat[193] = (float)zc;

        // normalize and compute logit
        float logit = bias;
        for (int j = 0; j < d; j++) {
            float norm = (feat[j] - mean[j]) / std[j];
            logit += norm * weight[j];
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```