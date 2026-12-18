```hypothesis
Family: label-stat (statistical features + linear). Anomalies in sinusoids (spikes, level shifts, frequency changes) manifest as clear deviations in global statistics (mean, variance, range, derivatives, autocorrelation, tail fractions). A linear model on 8 handcrafted features captures these better than per-byte linear, while inference costs only ~64 ops for features + 16 multiply-adds. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR_CANDIDATES = [1e-3, 3e-3]
L2_CANDIDATES = [1e-4, 1e-3]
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


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 8), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.std(axis=1)
    feats[:, 2] = Xf.max(axis=1) - Xf.min(axis=1)
    diff1 = np.abs(Xf[:, 1:] - Xf[:, :-1])
    feats[:, 3] = diff1.mean(axis=1)
    diff2 = np.abs(Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2])
    feats[:, 4] = diff2.mean(axis=1)
    xm = Xf - feats[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    feats[:, 5] = np.where(den > 0, num / den, 0.0)
    feats[:, 6] = (Xf > 200).mean(axis=1)
    feats[:, 7] = (Xf < 55).mean(axis=1)
    return feats


def softmax_grad(logits, y):
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_linear(Z, y, C, lr, l2, rng, epochs, batch):
    n, F = Z.shape
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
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
    n = X.shape[0]
    feats = extract_features(X)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    Z_train, y_train = feats[train_idx], y[train_idx]
    Z_val, y_val = feats[val_idx], y[val_idx]
    mean = Z_train.mean(axis=0).astype(np.float32)
    std = Z_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z_train = (Z_train - mean) / std
    Z_val = (Z_val - mean) / std
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr = LR_CANDIDATES[0]
    best_l2 = L2_CANDIDATES[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            W, b = train_linear(Z_train, y_train, C, lr, l2, rng, epochs, BATCH)
            acc = accuracy(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2
    Z_all = (feats - mean) / std
    rng = np.random.default_rng(SEED)
    epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_final, b_final = train_linear(Z_all, y, C, best_lr, best_l2, rng, epochs_all, BATCH)
    F = feats.shape[1]
    magic = 0x53544154  # "STAT"
    out = struct.pack("<4i", magic, F, C, 0)
    out += mean.tobytes()
    out += std.tobytes()
    out += W_final.astype(np.float32).tobytes()
    out += b_final.astype(np.float32).tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)(2 * F + F * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_raw = sum / 64.0f;
        float var = sum2 / 64.0f - mean_raw * mean_raw;
        float std_raw = (var > 0.0f) ? sqrtf(var) : 0.0f;
        feat[0] = mean_raw;
        feat[1] = std_raw;
        feat[2] = maxv - minv;
        float diff1_sum = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j + 1] - (float)xi[j];
            if (d < 0) d = -d;
            diff1_sum += d;
        }
        feat[3] = diff1_sum / 63.0f;
        float diff2_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
            if (d < 0) d = -d;
            diff2_sum += d;
        }
        feat[4] = diff2_sum / 62.0f;
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float dm = (float)xi[j] - mean_raw;
            den += dm * dm;
        }
        for (int j = 0; j < 63; j++) {
            float dm1 = (float)xi[j] - mean_raw;
            float dm2 = (float)xi[j + 1] - mean_raw;
            num += dm1 * dm2;
        }
        feat[5] = (den > 0.0f) ? num / den : 0.0f;
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > 200) cnt_high++;
            if (xi[j] < 55) cnt_low++;
        }
        feat[6] = (float)cnt_high / 64.0f;
        feat[7] = (float)cnt_low / 64.0f;
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - mean[f]) / std[f];
        }
        float scores[2] = {b[0], b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += feat[f] * W[f * C + 0];
            scores[1] += feat[f] * W[f * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```