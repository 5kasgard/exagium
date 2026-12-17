```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture better than per-byte linear models. Convolution shares weights across time, reducing parameters and CPU cost.  
Failure sign: If dev accuracy ≤ label-linear (≈0.95) or instructions/item exceed 2× label-linear, the family is not worthwhile.
```

```python
"""label-conv1d: 1D convolution (kernel 5, 8 filters) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Tunes filter count on last 20% of train.in, then retrains on all data.
Weights format: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 0.01, 1e-4, 64, 20, 50
K = 5          # kernel size (odd)
PAD = K // 2
CANDIDATE_F = [4, 8, 16]  # filter counts to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv_forward(x, W, b):  # x: (B, d), W: (F, K), b: (F,) -> (B, d, F)
    B, d = x.shape
    F, K = W.shape
    out = np.zeros((B, d, F), np.float32)
    for f in range(F):
        for k in range(K):
            idx = np.arange(d) - PAD + k
            valid = (idx >= 0) & (idx < d)
            out[valid, f] += x[:, idx[valid]] * W[f, k]
        out[:, f] += b[f]
    return out

def max_pool_forward(h):  # h: (B, d, F) -> (B, F), argmax: (B, F)
    B, d, F = h.shape
    pooled = np.max(h, axis=1)
    argmax = np.argmax(h, axis=1)
    return pooled, argmax

def linear_forward(pooled, W, b):  # pooled: (B, F), W: (C, F), b: (C,) -> (B, C)
    return pooled @ W.T + b

def softmax_cross_entropy(scores, y):
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    return loss, probs

def adam_update(params, grads, states, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = states[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(X, y, mean, std, params):
    F = params[0].shape[0]
    x = normalize(X, mean, std)
    h = conv_forward(x, params[0], params[1])
    h = np.maximum(h, 0)
    pooled, _ = max_pool_forward(h)
    scores = linear_forward(pooled, params[2], params[3])
    preds = np.argmax(scores, axis=1)
    return (preds == y).mean()

def train_split(X, y, mean, std, F, epochs, rng):
    n, d = X.shape
    C = 2
    # init
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / (F + C)), (C, F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]; yb = y[idx]
            # forward
            xbn = normalize(xb, mean, std)
            h = conv_forward(xbn, W_conv, b_conv)
            h_relu = np.maximum(h, 0)
            pooled, argmax = max_pool_forward(h_relu)
            scores = linear_forward(pooled, W_fc, b_fc)
            loss, probs = softmax_cross_entropy(scores, yb)
            # backward
            B = len(yb)
            dscores = probs
            dscores[np.arange(B), yb] -= 1.0
            dscores /= B
            # fc
            dW_fc = dscores.T @ pooled + L2 * W_fc
            db_fc = dscores.sum(0)
            dpooled = dscores @ W_fc
            # max pool
            dh_relu = np.zeros_like(h_relu)
            for b in range(B):
                for f in range(F):
                    dh_relu[b, argmax[b, f], f] = dpooled[b, f]
            # relu
            dh = dh_relu * (h > 0)
            # conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    idx_k = np.arange(d) - PAD + k
                    valid = (idx_k >= 0) & (idx_k < d)
                    dW_conv[f, k] = np.sum(dh[valid, f] * xbn[:, idx_k[valid]]) + L2 * W_conv[f, k]
                db_conv[f] = dh[:, f].sum()
            # update
            t += 1
            grads = [dW_conv, db_conv, dW_fc, db_fc]
            adam_update(params, grads, states, t, LR)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    rng = np.random.default_rng(SEED)

    # tuning split
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    best_F, best_acc = CANDIDATE_F[0], -1.0
    for F in CANDIDATE_F:
        params = train_split(X_train, y_train, mean, std, F, EPOCHS_TUNE, rng)
        acc = evaluate(X_val, y_val, mean, std, params)
        if acc > best_acc:
            best_acc, best_F = acc, F

    # retrain on all data with best_F
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    params = train_split(X, y, mean_all, std_all, best_F, EPOCHS_FULL, rng)
    W_conv, b_conv, W_fc, b_fc = params

    # pack weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, best_F, K, C)
    body = (mean_all.tobytes() + std_all.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weights format: magic 0x434E5631, int32 d, F, K, C; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int pad = K / 2;
    if (C != 2 || d != 64 || K % 2 == 0 || F <= 0 || C <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) inorm[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += inorm[idx] * conv_w[(long)f * K + kk];
                }
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pooled[f] = maxv;
        }

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int f = 0; f < F; f++) score += pooled[f] * fc_w[(long)c * F + f];
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```