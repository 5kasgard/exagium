```hypothesis
Family: label-conv1d — shared byte embedding + 1D CNN (kernel=3) + global max-pool + linear head.
Why: Anomalies (spike, level shift, frequency change) are local, translation-invariant temporal patterns. A 1D CNN with shared weights detects them at any position; global max-pool aggregates the strongest anomaly signal. The linear baseline (per-position embeddings) cannot model local interactions.
Failure signal: Dev accuracy ≤ label-linear, or inference cost > 2× label-linear.
```

```python
"""label-conv1d: shared embedding + 1D conv (kernel=3) + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x434E5631 ("CNV1"), d, E, H, K, C
  float32 emb[256*E], conv_w[H*E*K], conv_b[H], fc_w[H*C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100

# Hyperparameter grid searched on tuning split (last 20% of train)
CONFIGS = [
    {"E": 8, "H": 32, "K": 3, "lr": 3e-3, "epochs": 30},
    {"E": 16, "H": 64, "K": 3, "lr": 3e-3, "epochs": 30},
    {"E": 8, "H": 32, "K": 5, "lr": 3e-3, "epochs": 30},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng, d, E, H, K, C):
    # Shared embedding
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv: [H, E, K]
    conv_w = (rng.uniform(-1, 1, (H, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # FC: [H, C]
    fc_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return {"emb": emb, "conv_w": conv_w, "conv_b": conv_b, "fc_w": fc_w, "fc_b": fc_b}


def forward(params, X, d, E, H, K, C):
    """X: (N, d) uint8 -> logits (N, C)"""
    N = X.shape[0]
    # Embedding: (N, d, E)
    Z = params["emb"][X]  # (N, d, E)
    # Conv1D valid: output length L = d - K + 1
    L = d - K + 1
    # Im2col: (N, L, E*K)
    cols = np.lib.stride_tricks.sliding_window_view(Z, K, axis=1)  # (N, L, K, E)
    cols = cols.reshape(N, L, E * K)
    # Conv: (N, L, H)
    conv_out = cols @ params["conv_w"].reshape(H, E * K).T + params["conv_b"]  # (N, L, H)
    # ReLU
    conv_out = np.maximum(conv_out, 0)
    # Global max pool over L: (N, H)
    pooled = conv_out.max(axis=1)
    # FC: (N, C)
    logits = pooled @ params["fc_w"] + params["fc_b"]
    return logits, pooled, conv_out, cols, Z


def backward(params, grads, X, y, pooled, conv_out, cols, Z, d, E, H, K, C, L2):
    N = X.shape[0]
    # grads: dL/dlogits (N, C)
    # FC grads
    grads["fc_w"] += pooled.T @ grads["logits"] + L2 * params["fc_w"]
    grads["fc_b"] += grads["logits"].sum(axis=0)
    # dL/dpooled: (N, H)
    dpooled = grads["logits"] @ params["fc_w"].T
    # Max pool backward: route gradient to max positions
    dconv = np.zeros_like(conv_out)
    max_idx = conv_out.argmax(axis=1)  # (N, H)
    for n in range(N):
        for h in range(H):
            dconv[n, max_idx[n, h], h] = dpooled[n, h]
    # ReLU backward
    dconv *= (conv_out > 0)
    # Conv backward
    # dconv: (N, L, H), cols: (N, L, E*K)
    grads["conv_w"] += dconv.transpose(2, 0, 1).reshape(H, -1) @ cols.reshape(-1, E * K)
    grads["conv_w"] /= N
    grads["conv_w"] += L2 * params["conv_w"]
    grads["conv_b"] += dconv.sum(axis=(0, 1)) / N
    # dcols: (N, L, E*K)
    dcols = dconv @ params["conv_w"].reshape(H, E * K)
    # Embedding backward: scatter dcols back to Z positions
    dZ = np.zeros_like(Z, dtype=np.float32)
    dcols_reshaped = dcols.reshape(N, L, K, E)
    for k_off in range(K):
        dZ[:, k_off:k_off + L, :] += dcols_reshaped[:, :, k_off, :]
    # Embedding gradient: accumulate per byte value
    grads["emb"] += np.zeros_like(params["emb"])
    for v in range(256):
        mask = (X == v)
        if mask.any():
            grads["emb"][v] += dZ[mask].sum(axis=0) / N
    grads["emb"] += L2 * params["emb"]


def softmax_grad(logits, y):
    """Return dL/dlogits for cross-entropy, averaged over batch."""
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_config(cfg, X_tr, y_tr, X_val, y_val, d, C):
    rng = np.random.default_rng(SEED)
    E, H, K, lr, epochs = cfg["E"], cfg["H"], cfg["K"], cfg["lr"], cfg["epochs"]
    params = init_params(rng, d, E, H, K, C)
    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    n_tr = len(X_tr)
    best_val_acc = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out, cols, Z = forward(params, Xb, d, E, H, K, C)
            g_logits = softmax_grad(logits, yb)
            grads = {"logits": g_logits, "emb": 0, "conv_w": 0, "conv_b": 0, "fc_w": 0, "fc_b": 0}
            backward(params, grads, Xb, yb, pooled, conv_out, cols, Z, d, E, H, K, C, L2)
            t += 1
            for k in params:
                m, v = state[k]
                gr = grads[k]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits, _, _, _, _ = forward(params, X_val, d, E, H, K, C)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
    return best_params, best_val_acc, (E, H, K)


def pack_weights(d, C, E, H, K, params):
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6I", magic, d, E, H, K, C)
    body = (
        params["emb"].astype("<f4").tobytes() +
        params["conv_w"].astype("<f4").tobytes() +
        params["conv_b"].astype("<f4").tobytes() +
        params["fc_w"].astype("<f4").tobytes() +
        params["fc_b"].astype("<f4").tobytes()
    )
    return header + body


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    # Tuning split: last 20%
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split
    best_overall = None
    best_acc = -1
    best_cfg = None
    for cfg in CONFIGS:
        params, val_acc, arch = train_config(cfg, X_tr, y_tr, X_val, y_val, d, C)
        print(f"Config {cfg}: val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_acc:
            best_acc = val_acc
            best_overall = params
            best_cfg = cfg

    # Retrain best config on all data
    print(f"Best config: {best_cfg}, val_acc={best_acc:.4f}", file=sys.stderr)
    E, H, K = best_cfg["E"], best_cfg["H"], best_cfg["K"]
    rng = np.random.default_rng(SEED)
    params = init_params(rng, d, E, H, K, C)
    # Copy best_overall as initialization? No, retrain from scratch on all data for full epochs.
    # But to be deterministic and use the selected architecture, we retrain.
    # Use full epochs
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, cols, Z = forward(params, Xb, d, E, H, K, C)
            g_logits = softmax_grad(logits, yb)
            grads = {"logits": g_logits, "emb": 0, "conv_w": 0, "conv_b": 0, "fc_w": 0, "fc_b": 0}
            backward(params, grads, Xb, yb, pooled, conv_out, cols, Z, d, E, H, K, C, L2)
            t += 1
            for k in params:
                m, v = state[k]
                gr = grads[k]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= best_cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = pack_weights(d, C, E, H, K, params)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte (class index).
 * Weight format (little-endian):
 *   uint32 magic=0x434E5631 ("CNV1"), d, E, H, K, C
 *   float32 emb[256*E], conv_w[H*E*K], conv_b[H], fc_w[H*C], fc_b[C] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], K = hd[4], C = hd[5];
    if (d <= 0 || E <= 0 || H <= 0 || K <= 0 || C <= 0 || C > 256 || K > d) {
        fprintf(stderr, "bad weight dims\n"); return 3;
    }
    int L = d - K + 1;  // conv output length
    size_t expected = 24
        + 256L * E * 4
        + (long)H * E * K * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *conv_w = p; p += H * E * K;
    const float *conv_b = p; p += H;
    const float *fc_w = p; p += H * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *Z = malloc((size_t)d * E * sizeof(float));      // embedded sequence
    float *conv_out = malloc((size_t)L * H * sizeof(float));
    float *pooled = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            float *zt = Z + t * E;
            for (int j = 0; j < E; j++) zt[j] = e[j];
        }

        // Conv1D valid + ReLU
        for (int t = 0; t < L; t++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                const float *w = conv_w + h * E * K;
                for (int kk = 0; kk < K; kk++) {
                    const float *zt = Z + (t + kk) * E;
                    for (int j = 0; j < E; j++) {
                        sum += zt[j] * w[kk * E + j];
                    }
                }
                conv_out[t * H + h] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool over L
        for (int h = 0; h < H; h++) {
            float mx = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[t * H + h];
                if (v > mx) mx = v;
            }
            pooled[h] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * fc_w[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```