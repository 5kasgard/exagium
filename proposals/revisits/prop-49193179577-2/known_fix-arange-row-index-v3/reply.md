```hypothesis
We propose a Factorization Machine (FM) with per-field embeddings (14 fields, 256 values each, embedding dim K=8). FM captures pairwise feature interactions crucial for tabular data like Adult (e.g., education × occupation) while adding only O(d·K) parameters and O(d·K) compute per example. It should beat label-linear (0.8524) and approach label-gbdt (0.8664) with far lower inference cost (~1000 instructions/item). If it fails to beat label-linear, pairwise interactions are insufficient or the linear model already captures the signal.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only. Uses Field-aware FM with 14 fields, 256 values per field,
embedding dimension K. Trains with Adam on logistic loss, L2 regularization. Hyperparameters chosen on last 20% of train."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after offline tuning on the tuning split)
SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 50
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, K, lr, L2, batch, epochs, rng):
    """X: (n, 14) uint8, y: (n,) int64 (0/1). Returns (w0, w, v)."""
    n, d = X.shape
    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = np.zeros((d, 256, K), dtype=np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: linear part
            lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)

            # Forward: interaction part
            # embeddings for each field: (d, B, K) -> sum over fields -> (B, K)
            emb = v[np.arange(d)[:, None], xb.T]  # (d, B, K)
            S = emb.sum(axis=0)                   # (B, K)
            S2 = (emb ** 2).sum(axis=0)           # (B, K)
            inter = 0.5 * np.sum(S * S - S2, axis=1)  # (B,)

            logit = lin + inter
            p = sigmoid(logit)
            grad = (p - yb).astype(np.float32)    # (B,)

            # Gradients
            g_w0 = grad.mean()
            # grad_w: for each field i, value xb[:,i], add grad
            g_w = np.zeros_like(w)
            for i in range(d):
                np.add.at(g_w[i], xb[:, i], grad)
            g_w /= B
            g_w += L2 * w

            # grad_v: for each field i, value xb[:,i], add grad * (S - emb_i)
            g_v = np.zeros_like(v)
            for i in range(d):
                emb_i = emb[i]                     # (B, K)
                # grad_i = grad[:, None] * (S - emb_i)  # (B, K)
                grad_i = grad[:, None] * (S - emb_i)
                np.add.at(g_v[i], xb[:, i], grad_i)
            g_v /= B
            g_v += L2 * v

            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= lr * m_v_hat / (np.sqrt(v_v_hat) + eps)

    return w0, w, v

def evaluate(X, y, w0, w, v):
    n, d = X.shape
    lin = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    emb = v[np.arange(d)[:, None], X.T]
    S = emb.sum(axis=0)
    S2 = (emb ** 2).sum(axis=0)
    inter = 0.5 * np.sum(S * S - S2, axis=1)
    logit = lin + inter
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_main_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_main_y, tune_y = y[:-tune_size], y[-tune_size:]

    # Grid search on tuning split
    configs = [
        {"K": 8, "lr": 0.01, "L2": 1e-4, "batch": 256, "epochs": 50},
        {"K": 16, "lr": 0.005, "L2": 1e-4, "batch": 256, "epochs": 50},
        {"K": 8, "lr": 0.005, "L2": 1e-4, "batch": 256, "epochs": 100},
    ]
    best_acc = -1
    best_cfg = None
    best_params = None
    for cfg in configs:
        rng = np.random.default_rng(SEED)
        w0, w, v = train_fm(train_main_X, train_main_y, cfg["K"], cfg["lr"], cfg["L2"],
                            cfg["batch"], cfg["epochs"], rng)
        acc = evaluate(tune_X, tune_y, w0, w, v)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (w0, w, v)
        print(f"Config {cfg}: tune acc={acc:.4f}", file=sys.stderr)

    print(f"Best config: {best_cfg}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    w0, w, v = train_fm(X, y, best_cfg["K"], best_cfg["lr"], best_cfg["L2"],
                        best_cfg["batch"], best_cfg["epochs"], rng)

    # Write weights.bin
    # Magic: 0x464D4C31 ('FML1' little-endian)
    magic = 0x464D4C31
    C = card["classes"]
    out = struct.pack("<4i", magic, d, best_cfg["K"], C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per field). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x464D4C31), d, K, C, w0, w[d][256], v[d][256][K] (all little-endian). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 16);
    float w0 = p[0];
    float *w = p + 1;
    float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = w0;
        for (int j = 0; j < d; j++) lin += w[j * 256 + xi[j]];
        float S[64] = {0}, S2[64] = {0};
        for (int j = 0; j < d; j++) {
            const float *vj = v + (long)j * 256 * K + xi[j] * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vj[kk];
                S[kk] += val;
                S2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += 0.5f * (S[kk] * S[kk] - S2[kk]);
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```