```hypothesis
Family: label-diff (linear model on value + first/second differences per position).
Why: Anomalies in noisy sinusoids (spikes, level shifts, frequency changes) manifest as distinct deviations in temporal derivatives. Per-position value-only tables (label-linear) miss these derivative signatures. A linear model on [x_t, x_t-x_{t-1}, x_t-2x_{t-1}+x_{t-2}] captures local dynamics with only 192 features, keeping inference extremely fast.
Failure signal: If dev accuracy ≤ label-linear, the derivative features add no discriminative power for this anomaly type.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 192), dtype=np.float32)
    for t in range(64):
        feats[:, 3 * t] = Xf[:, t]
        if t == 0:
            feats[:, 3 * t + 1] = 0
            feats[:, 3 * t + 2] = 0
        elif t == 1:
            feats[:, 3 * t + 1] = Xf[:, t] - Xf[:, t - 1]
            feats[:, 3 * t + 2] = 0
        else:
            feats[:, 3 * t + 1] = Xf[:, t] - Xf[:, t - 1]
            feats[:, 3 * t + 2] = Xf[:, t] - 2 * Xf[:, t - 1] + Xf[:, t - 2]
    return feats


def softmax_grad(logits, y):
    batch, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch


def train_lr(Z, y, C, lr, l2, rng, n_epochs):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2 = 0.9, 0.999
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(0)
            t += 1
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    n = len(X_bytes)
    n_tune = n // 5
    idx = np.arange(n)
    train_idx, tune_idx = idx[:-n_tune], idx[-n_tune:]

    X_train, y_train = X_bytes[train_idx], y[train_idx]
    X_tune, y_tune = X_bytes[tune_idx], y[tune_idx]

    feats_train = compute_features(X_train)
    feat_mean = feats_train.mean(axis=0)
    feat_std = feats_train.std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0

    Z_train = (feats_train - feat_mean) / feat_std

    feats_tune = compute_features(X_tune)
    Z_tune = (feats_tune - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_lr, best_l2 = LR_GRID[0], L2_GRID[0]

    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_train)))

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_lr(Z_train, y_train, C, lr, l2, rng, n_epochs)
            acc = evaluate(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    feats_all = compute_features(X_bytes)
    feat_mean_all = feats_all.mean(axis=0)
    feat_std_all = feats_all.std(axis=0)
    feat_std_all[feat_std_all < 1e-6] = 1.0
    Z_all = (feats_all - feat_mean_all) / feat_std_all

    rng = np.random.default_rng(SEED)
    n_epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_all)))
    W_final, b_final = train_lr(Z_all, y, C, best_lr, best_l2, rng, n_epochs_all)

    feat_dim = 192
    out = struct.pack("<4i", 0x44494646, d, C, feat_dim)
    out += feat_mean_all.astype("<f4").tobytes()
    out += feat_std_all.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], feat_dim = hd[3];
    if (d != 64 || C != 2 || feat_dim != 192) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * feat_dim * 2 + 4L * feat_dim * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + feat_dim;
    const float *W = std + feat_dim;
    const float *b = W + (long)feat_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * feat_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int t = 0; t < 64; t++) {
            float val = xi[t];
            float diff1 = (t == 0) ? 0.0f : val - xi[t - 1];
            float diff2 = (t <= 1) ? 0.0f : val - 2.0f * xi[t - 1] + xi[t - 2];
            feat[3 * t] = (val - mean[3 * t]) / std[3 * t];
            feat[3 * t + 1] = (diff1 - mean[3 * t + 1]) / std[3 * t + 1];
            feat[3 * t + 2] = (diff2 - mean[3 * t + 2]) / std[3 * t + 2];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < feat_dim; f++) {
                sum += feat[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```