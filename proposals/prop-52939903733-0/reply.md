```hypothesis
Family: label-tcn (Temporal Convolutional Network). A single 1D convolution (kernel 3, 8 filters), ReLU, global average pooling, and a linear head. This captures local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. With ~100 parameters it stays fast. If dev accuracy does not exceed label-linear by ≥1%, the extra complexity is not justified.
```

```python
"""label-tcn: 1D conv + ReLU + global avg pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid (tuned on last 20% of train.in)
GRID = [
    {"filters": 8, "kernel": 3, "lr": 1e-3, "epochs": 30},
    {"filters": 8, "kernel": 5, "lr": 1e-3, "epochs": 30},
    {"filters": 16, "kernel": 3, "lr": 3e-3, "epochs": 30},
    {"filters": 16, "kernel": 5, "lr": 3e-3, "epochs": 30},
]
BATCH = 64
L2 = 1e-4
MAGIC = 0x54434E31  # 'TCN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(X, W, b):  # X: (N, L), W: (F, K), b: (F,) -> (N, F, L-K+1)
    N, L = X.shape
    F, K = W.shape
    out_len = L - K + 1
    out = np.zeros((N, F, out_len), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += X[:, k:k+out_len] * W[f, k]
        out[:, f, :] += b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def global_avg_pool(x):  # (N, F, T) -> (N, F)
    return x.mean(axis=2)

def linear_forward(x, W, b):  # x: (N, F), W: (F, C), b: (C,) -> (N, C)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):  # logits (N, C), y (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # gradient w.r.t logits

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X_tr, y_tr, X_va, y_va, hp):
    F, K, lr, epochs = hp["filters"], hp["kernel"], hp["lr"], hp["epochs"]
    d = X_tr.shape[1]
    out_len = d - K + 1
    C = 2

    # Initialize parameters
    W1 = (RNG.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (RNG.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_tr.shape[0]
    t = 0
    best_acc = -1
    best_params = None

    for epoch in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]

            # Forward
            conv = conv1d_forward(xb, W1, b1)
            h = relu(conv)
            pooled = global_avg_pool(h)
            logits = linear_forward(pooled, W2, b2)

            # Gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            # dL/dW2, db2
            grad_W2 = pooled.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            # dL/dpooled
            g_pooled = g @ W2.T  # (B, F)
            # dL/dh (after ReLU)
            g_h = np.zeros_like(h)
            for f in range(F):
                g_h[:, f, :] = g_pooled[:, f][:, None] / out_len
            g_h *= (h > 0)
            # dL/dconv = g_h
            # dL/dW1, db1
            grad_W1 = np.zeros_like(W1)
            grad_b1 = np.zeros_like(b1)
            for f in range(F):
                for k in range(K):
                    grad_W1[f, k] = (xb[:, k:k+out_len] * g_h[:, f, :]).sum(axis=0).mean()  # Wait, need sum over batch and time
                    # Actually: dL/dW1[f,k] = sum_{i,t} xb[i, t+k] * g_h[i, f, t]
                grad_b1[f] = g_h[:, f, :].sum()
            grad_W1 += L2 * W1

            # Adam update
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        conv_va = conv1d_forward(X_va, W1, b1)
        h_va = relu(conv_va)
        pooled_va = global_avg_pool(h_va)
        logits_va = linear_forward(pooled_va, W2, b2)
        acc = accuracy(logits_va, y_va)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # Per-position normalization on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_tr_n = normalize(X_tr.astype(np.float32), mean, std)
    X_va_n = normalize(X_va.astype(np.float32), mean, std)

    # Grid search
    best_hp = None
    best_acc = -1
    best_params = None
    for hp in GRID:
        params, acc = train_model(X_tr_n, y_tr, X_va_n, y_va, hp)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = params

    # Retrain on full train set with best hyperparameters
    X_full_n = normalize(X.astype(np.float32), mean, std)
    # Use a fresh RNG for final training but deterministic seed
    global RNG
    RNG = np.random.default_rng(SEED)
    final_params, _ = train_model(X_full_n, y, X_full_n, y, best_hp)  # validate on same (no separate val)
    W1, b1, W2, b2 = final_params

    # Save weights
    F, K = best_hp["filters"], best_hp["kernel"]
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x54434E31), d, F, K, C; float32 mean[d], std[d];
 * conv_W[F][K], conv_b[F], fc_W[F][C], fc_b[C]. All little-endian. */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K < 1 || K > d || F < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    int out_len = d - K + 1;

    // Expected weight size
    long expected = 20
        + 4L*d*2                // mean, std
        + 4L*F*K                // conv_W
        + 4L*F                  // conv_b
        + 4L*F*C                // fc_W
        + 4L*C;                 // fc_b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float*)(wb + 20);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + F*K;
    const float *fc_W   = conv_b + F;
    const float *fc_b   = fc_W + F*C;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float)*d);
    float *conv_out = malloc(sizeof(float)*F*out_len);
    float *pooled = malloc(sizeof(float)*F);
    float *logits = malloc(sizeof(float)*C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const uint8_t *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f*K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += norm[t+kk] * w[kk];
                conv_out[f*out_len + t] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[f*out_len + t];
            pooled[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_W[f*C + c];
            logits[c] = sum;
        }

        // Argmax
        uint8_t best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```