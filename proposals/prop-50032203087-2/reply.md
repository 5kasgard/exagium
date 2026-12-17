```hypothesis
The anomaly task requires detecting brief, localized deviations (spikes, level shifts, frequency changes) in 64‑sample sinusoidal windows. A linear model on per‑sample z‑scores cannot easily capture such translation‑invariant patterns. A tiny 1D convolution (4–16 filters, kernel 3–7) followed by global max‑pooling and a linear head provides translation invariance with very few parameters (~1–2 k) and low inference cost (≈2 k FLOPs). If dev accuracy does not beat label‑linear by ≥0.5 pp, the extra complexity is not warranted.
```

```python
"""label-conv1d: tiny 1D CNN for fixed‑size byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid searched on the tuning split (last 20% of train.in)
GRID = [
    {"F": 4, "K": 3},
    {"F": 4, "K": 5},
    {"F": 4, "K": 7},
    {"F": 8, "K": 3},
    {"F": 8, "K": 5},
    {"F": 8, "K": 7},
    {"F": 16, "K": 3},
    {"F": 16, "K": 5},
]
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)


def conv1d_maxpool(X, W, b):
    """X: (N, d), W: (F, K), b: (F,) -> (N, F) after valid conv + ReLU + max over time."""
    N, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    # Compute convolution for all filters at once using im2col (small sizes, so loops are fine)
    out = np.zeros((N, F), dtype=np.float32)
    for f in range(F):
        max_vals = np.full(N, -np.inf, dtype=np.float32)
        for t in range(out_len):
            # dot product of X[:, t:t+K] with W[f]
            vals = np.dot(X[:, t:t+K], W[f]) + b[f]
            np.maximum(max_vals, vals, out=max_vals)
        out[:, f] = np.maximum(max_vals, 0)  # ReLU
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) int. Returns gradient wrt logits (N, C)."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def train_model(X_tr, y_tr, X_val, y_val, F, K, rng):
    d = X_tr.shape[1]
    C = 2
    # per-sample statistics on training set
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    X_tr_n = normalize(X_tr, mean, std)
    X_val_n = normalize(X_val, mean, std)

    # He initialization for conv weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    # Adam state
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_acc = -1.0
    best_params = None
    wait = 0

    n_tr = X_tr_n.shape[0]
    steps_per_epoch = math.ceil(n_tr / BATCH)
    max_steps = MAX_EPOCHS * steps_per_epoch

    for step in range(max_steps):
        # minibatch
        idx = rng.integers(0, n_tr, size=BATCH)
        xb = X_tr_n[idx]
        yb = y_tr[idx]

        # forward
        h = conv1d_maxpool(xb, W_conv, b_conv)          # (B, F)
        logits = h @ W_lin + b_lin                       # (B, C)
        g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

        # backward
        g_W_lin = h.T @ g_logits + L2 * W_lin
        g_b_lin = g_logits.sum(axis=0)
        g_h = g_logits @ W_lin.T                         # (B, F)

        # ReLU backward
        g_h_pre = g_h * (h > 0)                          # (B, F)

        # conv backward: for each filter, gradient is sum over time of g_h_pre[:,f] * xb[:,t:t+K]
        g_W_conv = np.zeros_like(W_conv)
        g_b_conv = np.zeros_like(b_conv)
        out_len = d - K + 1
        for f in range(F):
            g_b_conv[f] = g_h_pre[:, f].sum()
            for t_idx in range(out_len):
                g_W_conv[f] += np.dot(g_h_pre[:, f], xb[:, t_idx:t_idx+K])
        g_W_conv += L2 * W_conv

        grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation every epoch
        if (step + 1) % steps_per_epoch == 0:
            h_val = conv1d_maxpool(X_val_n, W_conv, b_conv)
            logits_val = h_val @ W_lin + b_lin
            pred = logits_val.argmax(axis=1)
            val_acc = (pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

    # restore best
    if best_params is not None:
        W_conv, b_conv, W_lin, b_lin = best_params
    return mean, std, W_conv, b_conv, W_lin, b_lin, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X_all.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_hp = None
    best_weights = None

    for hp in GRID:
        F, K = hp["F"], hp["K"]
        print(f"Trying F={F}, K={K}", file=sys.stderr)
        mean, std, W_conv, b_conv, W_lin, b_lin, val_acc = train_model(
            X_tr, y_tr, X_val, y_val, F, K, rng
        )
        print(f"  val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_acc:
            best_acc = val_acc
            best_hp = hp
            best_weights = (mean, std, W_conv, b_conv, W_lin, b_lin)

    print(f"Best: F={best_hp['F']}, K={best_hp['K']}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full training set with best hyperparameters
    F, K = best_hp["F"], best_hp["K"]
    mean, std, W_conv, b_conv, W_lin, b_lin, _ = train_model(
        X_all, y_all, X_val, y_val, F, K, rng  # X_val/y_val only used for early stopping, but we can reuse
    )

    # Pack weights
    # Magic: 0x434F4E56 ("CONV")
    # int32: d, F, K, C
    # float32: mean[d], std[d]
    # float32: W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    header = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20L
                  + 4L * d * 2       /* mean, std */
                  + 4L * F * K       /* W_conv */
                  + 4L * F           /* b_conv */
                  + 4L * F * C       /* W_lin */
                  + 4L * C;          /* b_lin */
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin  + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        }

        // conv1d + ReLU + max over time
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * W_conv[(long)f * K + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            pooled[f] = maxv > 0.0f ? maxv : 0.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```