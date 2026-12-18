```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 3, ReLU, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model cannot capture jointly. A small CNN shares weights across time, detects such patterns, and stays extremely fast/light.
Failure signal: If dev accuracy does not beat label-linear by ≥0.5 % (or matches it at higher CPU cost), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score → Conv1D(8 filters, kernel=3, pad=1) → ReLU → GlobalAvgPool → Linear(2).
Hyperparameters fixed (lr=1e-3, L2=1e-4, batch=64, epochs=100)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
F, K, C = 8, 3, 2          # filters, kernel size, classes
PAD = K // 2                # =1 for K=3
MAGIC = 0x434E4E31          # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):          # x: (N, L), W: (F, K), b: (F,) → (N, F, L)
    N, L = x.shape
    out = np.zeros((N, F, L), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            idx = k - PAD
            if idx < 0:
                src = np.zeros_like(x)
                src[:, -idx:] = x[:, :idx]
            elif idx > 0:
                src = np.zeros_like(x)
                src[:, :-idx] = x[:, idx:]
            else:
                src = x
            out[:, f] += src * W[f, k]
        out[:, f] += b[f]
    return np.maximum(out, 0)         # ReLU

def conv1d_backward(g, x, W):         # g: (N, F, L), x: (N, L) → dW (F,K), db (F,), dx (N,L)
    N, L = x.shape
    dW = np.zeros((F, K), dtype=np.float32)
    db = np.zeros(F, dtype=np.float32)
    dx = np.zeros_like(x)
    for f in range(F):
        db[f] = g[:, f].sum()
        for k in range(K):
            idx = k - PAD
            if idx < 0:
                dW[f, k] = (g[:, f, -idx:] * x[:, :idx]).sum()
                dx[:, :idx] += g[:, f, -idx:] * W[f, k]
            elif idx > 0:
                dW[f, k] = (g[:, f, :-idx] * x[:, idx:]).sum()
                dx[:, idx:] += g[:, f, :-idx] * W[f, k]
            else:
                dW[f, k] = (g[:, f] * x).sum()
                dx += g[:, f][:, None] * W[f, k]
    return dW, db, dx

def linear_forward(x, W, b):          # x: (N, F), W: (F, C), b: (C,) → (N, C)
    return x @ W + b

def linear_backward(g, x, W):         # g: (N, C), x: (N, F) → dW (F,C), db (C,), dx (N,F)
    dW = x.T @ g
    db = g.sum(axis=0)
    dx = g @ W.T
    return dW, db, dx

def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: first 80% train, last 20% tune (file order)
    split = int(0.8 * n)
    idx_train, idx_tune = np.arange(split), np.arange(split, n)

    # per-position z-score on train split
    mu = X[idx_train].mean(axis=0).astype(np.float32)
    sd = X[idx_train].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_):
        return ((X_.astype(np.float32) - mu) / sd).astype(np.float32)

    X_train = normalize(X[idx_train])
    y_train = y[idx_train]
    X_tune = normalize(X[idx_tune])
    y_tune = y[idx_tune]

    rng = np.random.default_rng(SEED)
    # init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    best_acc, best_params = -1, None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            x, yy = X_train[idx], y_train[idx]

            # forward
            h = conv1d_forward(x, W_conv, b_conv)          # (B, F, L)
            pooled = h.mean(axis=2)                        # (B, F)
            logits = linear_forward(pooled, W_lin, b_lin)  # (B, C)

            # loss gradient
            g = softmax_cross_entropy_grad(logits, yy)     # (B, C)

            # backward
            dW_lin, db_lin, dpooled = linear_backward(g, pooled, W_lin)
            dh = np.zeros_like(h)
            for f in range(F):
                dh[:, f] = dpooled[:, f] / h.shape[2]      # gradient of mean
            dh *= (h > 0)                                  # ReLU
            dW_conv, db_conv, _ = conv1d_backward(dh, x, W_conv)

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            # Adam step with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = adam_m[i], adam_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # tune accuracy
        h_tune = conv1d_forward(X_tune, W_conv, b_conv)
        pooled_tune = h_tune.mean(axis=2)
        logits_tune = linear_forward(pooled_tune, W_lin, b_lin)
        pred_tune = logits_tune.argmax(axis=1)
        acc = (pred_tune == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # retrain on all data with best hyperparams (using all-data normalization)
    mu_all = X.mean(axis=0).astype(np.float32)
    sd_all = X.std(axis=0).astype(np.float32)
    sd_all[sd_all == 0] = 1.0
    X_all = ((X.astype(np.float32) - mu_all) / sd_all).astype(np.float32)

    W_conv, b_conv, W_lin, b_lin = best_params
    params = [W_conv, b_conv, W_lin, b_lin]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X_all[idx], y[idx]
            h = conv1d_forward(x, W_conv, b_conv)
            pooled = h.mean(axis=2)
            logits = linear_forward(pooled, W_lin, b_lin)
            g = softmax_cross_entropy_grad(logits, yy)
            dW_lin, db_lin, dpooled = linear_backward(g, pooled, W_lin)
            dh = np.zeros_like(h)
            for f in range(F):
                dh[:, f] = dpooled[:, f] / h.shape[2]
            dh *= (h > 0)
            dW_conv, db_conv, _ = conv1d_backward(dh, x, W_conv)
            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = adam_m[i], adam_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, F, K, C; then mu[d], sd[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    body = (mu_all.tobytes() + sd_all.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int PAD = K/2;
    long expected = 20L + 4L*( (long)d*2 + (long)F*K + F + (long)F*C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W_conv = p; p += (long)F*K;
    const float *b_conv = p; p += F;
    const float *W_lin  = p; p += (long)F*C;
    const float *b_lin  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * W_conv[(long)f*K + kk];
                }
                conv_out[(long)f*d + t] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[(long)f*d + t];
            pooled[f] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int f = 0; f < F; f++) s += pooled[f] * W_lin[(long)f*C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```