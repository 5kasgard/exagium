```hypothesis
Family: label-conv1d — a tiny 1D CNN (kernel 5, 8 filters, ReLU, global max-pool, linear) on per-position z-scored bytes.
Why: anomalies are local (spike, level shift, frequency change) so a width-5 kernel captures them better than a linear model.
Failure sign: dev accuracy ≤ label-linear (≈0.95) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1d(k=5, 8 filters, pad=2) → ReLU → GlobalMaxPool → Linear(2).
Hyper-parameters (kernel, filters, lr, epochs) chosen on last 20% of train (tuning split)."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyper-parameter grid searched on tuning split
KERNEL_CHOICES = [3, 5, 7]
FILTER_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-2, 3e-3, 1e-3]
EPOCHS_MAX = 60
BATCH = 64
L2 = 1e-4
SAMPLES_BUDGET = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_params(X_train):
    """Return mean, std per position (float32)."""
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    return mu, sd


def normalize(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)


def conv1d_forward(x, W, b):  # x: (N, 1, L), W: (F, 1, K), b: (F,)
    N, _, L = x.shape
    F, _, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    out = np.zeros((N, F, L), dtype=np.float32)
    for f in range(F):
        for i in range(L):
            out[:, f, i] = (x_pad[:, 0, i:i + K] * W[f, 0]).sum(axis=1) + b[f]
    return out


def relu(x):
    return np.maximum(x, 0)


def global_max_pool(x):  # (N, F, L) -> (N, F)
    return x.max(axis=2)


def linear_forward(x, W, b):  # x: (N, F), W: (F, C), b: (C,)
    return x @ W + b


def softmax_cross_entropy_grad(logits, y):  # logits (N, C), y (N,)
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits


def train_conv(X_tr, y_tr, X_val, y_val, K, F, lr):
    """Train one config, return (val_acc, params_dict)."""
    N, L = X_tr.shape
    C = 2
    # He init
    W_conv = (RNG.normal(0, math.sqrt(2.0 / K), (F, 1, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin = (RNG.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(EPOCHS_MAX, max(1, math.ceil(SAMPLES_BUDGET / N)))
    best_val_acc = -1.0
    best_params = None

    for ep in range(epochs):
        order = RNG.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_tr[idx][:, None, :]  # (B, 1, L)
            y = y_tr[idx]

            # Forward
            h = conv1d_forward(x, W_conv, b_conv)
            h = relu(h)
            h = global_max_pool(h)
            logits = linear_forward(h, W_lin, b_lin)

            # Loss grad
            g_logits = softmax_cross_entropy_grad(logits, y)  # (B, C)
            # Linear grad
            g_W_lin = h.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            g_h = g_logits @ W_lin.T  # (B, F)
            # Pool grad (max)
            g_pool = np.zeros_like(h)  # (B, F)
            # We need argmax positions from forward pass
            # Recompute or store; store for simplicity
            # Actually we need the pre-pool activations to route grad.
            # Let's recompute max positions:
            pre_pool = relu(conv1d_forward(x, W_conv, b_conv))  # (B, F, L)
            max_pos = pre_pool.argmax(axis=2)  # (B, F)
            for b_idx in range(g_h.shape[0]):
                for f_idx in range(F):
                    g_pool[b_idx, f_idx, max_pos[b_idx, f_idx]] = g_h[b_idx, f_idx]
            # ReLU grad
            g_relu = g_pool * (pre_pool > 0)
            # Conv grad
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            pad = K // 2
            x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
            for f in range(F):
                for i in range(L):
                    window = x_pad[:, 0, i:i + K]  # (B, K)
                    g_W_conv[f, 0] += (g_relu[:, f, i][:, None] * window).sum(axis=0)
                    g_b_conv[f] += g_relu[:, f, i].sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        x_val = X_val[:, None, :]
        h = conv1d_forward(x_val, W_conv, b_conv)
        h = relu(h)
        h = global_max_pool(h)
        logits = linear_forward(h, W_lin, b_lin)
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Normalization on training portion only
    mu, sd = zscore_params(X_tr)
    X_tr_n = normalize(X_tr, mu, sd)
    X_val_n = normalize(X_val, mu, sd)

    best_score = -1.0
    best_cfg = None
    best_params = None

    for K in KERNEL_CHOICES:
        for F in FILTER_CHOICES:
            for lr in LR_CHOICES:
                score, params = train_conv(X_tr_n, y_tr, X_val_n, y_val, K, F, lr)
                if score > best_score:
                    best_score = score
                    best_cfg = (K, F, lr)
                    best_params = params
                    print(f"  new best: K={K} F={F} lr={lr} val_acc={score:.4f}", file=sys.stderr)

    K, F, lr = best_cfg
    W_conv, b_conv, W_lin, b_lin = best_params

    # Retrain on full training set with best config
    X_full_n = normalize(X, mu, sd)
    _, final_params = train_conv(X_full_n, y, X_val_n, y_val, K, F, lr)
    W_conv, b_conv, W_lin, b_lin = final_params

    # Pack weights: magic, d, K, F, C, mu[d], sd[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.reshape(-1).astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.reshape(-1).astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic=0x434F4E56, d, K, F, C
 *   float32 mu[d], sd[d]
 *   float32 W_conv[F][K]   (filter-major, channel=1 implicit)
 *   float32 b_conv[F]
 *   float32 W_lin[F][C]
 *   float32 b_lin[C] */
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbytes;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K % 2 == 0 || F <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    float *mu = (float *)(hd + 5);
    float *sd = mu + d;
    float *W_conv = sd + d;
    float *b_conv = W_conv + (size_t)F * K;
    float *W_lin = b_conv + F;
    float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));  // after ReLU
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += norm[idx] * wf[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```