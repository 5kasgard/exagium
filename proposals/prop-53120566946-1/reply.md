```hypothesis
Family: label-conv1d – a tiny 1D CNN (kernel 3 or 5, 4–16 channels, ReLU, global average pooling, linear).
Why: anomalies are local (spike, level shift, frequency change) in 64-sample sinusoids; a linear model on raw bytes cannot easily learn translation-invariant local patterns. A small CNN with weight sharing across time captures these efficiently.
Failure signal: if dev accuracy does not beat label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyper-parameter grid searched on the last 20 % of train.in (tuning split)
GRID = {
    "channels": [4, 8, 16],
    "kernel":   [3, 5],
    "lr":       [1e-2, 3e-3],
    "epochs":   [30, 60],
}
BATCH = 64
L2 = 1e-4
VAL_FRAC = 0.2  # last 20 %

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def forward(X, W_conv, b_conv, W_fc, b_fc):
    # X: (N, d) float32
    N, d = X.shape
    C_out, K = W_conv.shape
    T = d - K + 1
    # convolution
    H = np.zeros((N, C_out, T), dtype=np.float32)
    for c in range(C_out):
        for t in range(T):
            H[:, c, t] = X[:, t:t+K] @ W_conv[c] + b_conv[c]
    H = np.maximum(H, 0)  # ReLU
    # global average pooling
    pooled = H.mean(axis=2)  # (N, C_out)
    # linear
    logits = pooled @ W_fc + b_fc  # (N, 2)
    return logits, H

def loss_grad(logits, y):
    # softmax cross-entropy gradient
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_one(X_tr, y_tr, X_val, y_val, C_out, K, lr, epochs):
    rng = np.random.default_rng(SEED)
    d = X_tr.shape[1]
    T = d - K + 1
    # init
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (C_out, K)).astype(np.float32))
    b_conv = np.zeros(C_out, dtype=np.float32)
    W_fc   = (rng.normal(0, math.sqrt(2.0 / C_out), (C_out, 2)).astype(np.float32))
    b_fc   = np.zeros(2, dtype=np.float32)
    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X_tr.shape[0]
    best_val = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, H = forward(xb, W_conv, b_conv, W_fc, b_fc)
            g = loss_grad(logits, yb)  # (B, 2)
            # backprop
            # fc
            pooled = H.mean(axis=2)  # (B, C_out)
            g_W_fc = pooled.T @ g + L2 * W_fc
            g_b_fc = g.sum(axis=0)
            # pool -> H
            g_pooled = g @ W_fc.T  # (B, C_out)
            g_H = g_pooled[:, :, None] / T  # (B, C_out, 1)
            # ReLU
            g_H *= (H > 0)
            # conv
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for c in range(C_out):
                for k in range(K):
                    g_W_conv[c, k] = (g_H[:, c, 0] * xb[:, k]).sum() + L2 * W_conv[c, k]
                g_b_conv[c] = g_H[:, c, 0].sum()
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        val_logits, _ = forward(X_val, W_conv, b_conv, W_fc, b_fc)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # compute mean/std on training portion (for tuning)
    mean = X_tr.mean(axis=0).astype(np.float32)
    std  = X_tr.std(axis=0).astype(np.float32)
    X_tr_n = normalize(X_tr.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)

    best_score = -1.0
    best_cfg = None
    best_weights = None
    for ch in GRID["channels"]:
        for K in GRID["kernel"]:
            if K > d: continue
            for lr in GRID["lr"]:
                for ep in GRID["epochs"]:
                    score, weights = train_one(X_tr_n, y_tr, X_val_n, y_val, ch, K, lr, ep)
                    if score > best_score:
                        best_score = score
                        best_cfg = (ch, K, lr, ep)
                        best_weights = weights
    print(f"Best cfg: channels={best_cfg[0]}, kernel={best_cfg[1]}, lr={best_cfg[2]}, epochs={best_cfg[3]}, val_acc={best_score:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all  = X.std(axis=0).astype(np.float32)
    X_all_n = normalize(X.astype(np.float32), mean_all, std_all)
    _, final_weights = train_one(X_all_n, y, X_all_n, y, *best_cfg)  # reuse same function, validation not used
    W_conv, b_conv, W_fc, b_fc = final_weights

    # Write weights.bin
    # Magic: 0x434E5631 ("CNV1")
    # int32: d, K, C_out, C
    # float32: mean[d], std[d], W_conv[C_out*K], b_conv[C_out], W_fc[C_out*C], b_fc[C]
    ch, K, _, _ = best_cfg
    magic = 0x434E5631
    header = struct.pack("<5i", magic, d, K, ch, C)
    body = (
        mean_all.tobytes() +
        std_all.tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C_out = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K < 1 || K > d || C_out < 1 || C_out > 64) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    int T = d - K + 1;
    long expected = 20L + (long)d * 4 * 2 + (long)C_out * K * 4 + (long)C_out * 4 + (long)C_out * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)C_out * K;
    const float *W_fc = b_conv + C_out;
    const float *b_fc = W_fc + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *H = malloc((long)C_out * T * sizeof(float));
    float *pooled = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        // convolution + ReLU
        for (int c = 0; c < C_out; c++) {
            const float *wc = W_conv + (long)c * K;
            float bc = b_conv[c];
            for (int t = 0; t < T; t++) {
                float sum = bc;
                for (int kk = 0; kk < K; kk++) sum += in_f[t + kk] * wc[kk];
                H[(long)c * T + t] = fmaxf(sum, 0.0f);
            }
        }
        // global average pooling
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int t = 0; t < T; t++) sum += H[(long)c * T + t];
            pooled[c] = sum / T;
        }
        // linear
        for (int c2 = 0; c2 < C; c2++) {
            float sum = b_fc[c2];
            for (int c = 0; c < C_out; c++) sum += pooled[c] * W_fc[(long)c * C + c2];
            logits[c2] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```