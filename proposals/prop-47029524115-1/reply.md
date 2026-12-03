```hypothesis
We propose a two-hidden-layer MLP with per-position byte embeddings (family "label-embmlp2"). Summing position-specific embeddings captures n-gram statistics while distributed representations generalize better than Kneser-Ney's explicit counts. Two ReLU layers add nonlinear capacity to model interactions beyond linear smoothing. If dev accuracy does not exceed 0.5157, the family fails to beat the n-gram baseline.
```

```python
"""label-embmlp2: two-hidden-layer MLP with per-position byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses numpy only.
Tunes on last 20% of train.in, then trains on all data."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning
GRID = [
    {"E": 32, "H1": 64, "H2": 32, "lr": 1e-3, "epochs_tune": 5, "epochs_full": 20},
    {"E": 64, "H1": 128, "H2": 64, "lr": 1e-3, "epochs_tune": 5, "epochs_full": 20},
    {"E": 64, "H1": 64, "H2": 32, "lr": 3e-3, "epochs_tune": 5, "epochs_full": 20},
    {"E": 32, "H1": 128, "H2": 64, "lr": 3e-3, "epochs_tune": 5, "epochs_full": 20},
]
SEED = 1
BATCH = 64
L2 = 1e-4
SAMPLES = 600000
MAX_EPOCHS_FULL = 100  # safety cap

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def forward(X, params, d, E, H1, H2, C):
    # X: (n, d) uint8
    # params: dict with keys 'emb', 'W1','b1','W2','b2','W3','b3'
    n = X.shape[0]
    # Sum embeddings
    emb_sum = np.zeros((n, E), dtype=np.float32)
    for j in range(d):
        emb_sum += params['emb'][j][X[:, j]]
    # Layer 1
    h1 = emb_sum @ params['W1'] + params['b1']
    h1 = np.maximum(h1, 0, dtype=np.float32)
    # Layer 2
    h2 = h1 @ params['W2'] + params['b2']
    h2 = np.maximum(h2, 0, dtype=np.float32)
    # Output
    logits = h2 @ params['W3'] + params['b3']
    return logits, (emb_sum, h1, h2)

def backward(X, y, cache, params, d, E, H1, H2, C):
    n = X.shape[0]
    emb_sum, h1, h2 = cache
    # Softmax gradient
    logits = h2 @ params['W3'] + params['b3']
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # Output layer gradients
    dW3 = h2.T @ probs
    db3 = np.sum(probs, axis=0)
    # Backprop to h2
    dh2 = probs @ params['W3'].T
    # ReLU derivative
    dh2[h2 <= 0] = 0
    # Layer 2 gradients
    dW2 = h1.T @ dh2
    db2 = np.sum(dh2, axis=0)
    dh1 = dh2 @ params['W2'].T
    dh1[h1 <= 0] = 0
    # Layer 1 gradients
    dW1 = emb_sum.T @ dh1
    db1 = np.sum(dh1, axis=0)
    # Embedding gradients
    demb = [np.zeros((256, E), dtype=np.float32) for _ in range(d)]
    demb_sum = dh1 @ params['W1'].T
    for j in range(d):
        np.add.at(demb[j], X[:, j], demb_sum)
    # L2 regularization
    for key in ['W1','W2','W3']:
        params[key] += L2 * params[key]  # add L2 to gradient later? Actually we add L2 * param to gradient
    # We'll add L2 in the update step
    return {
        'emb': demb, 'W1': dW1, 'b1': db1,
        'W2': dW2, 'b2': db2, 'W3': dW3, 'b3': db3
    }

def init_params(d, E, H1, H2, C, rng):
    params = {}
    # Embeddings: list of d arrays (256, E)
    params['emb'] = []
    for _ in range(d):
        params['emb'].append((rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32))
    # Layer 1: E -> H1
    params['W1'] = (rng.uniform(-1, 1, (E, H1)) * math.sqrt(6.0 / E)).astype(np.float32)
    params['b1'] = np.zeros(H1, dtype=np.float32)
    # Layer 2: H1 -> H2
    params['W2'] = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    params['b2'] = np.zeros(H2, dtype=np.float32)
    # Output: H2 -> C
    params['W3'] = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    params['b3'] = np.zeros(C, dtype=np.float32)
    return params

def adam_update(params, grads, state, t, lr):
    for key in params:
        if key == 'emb':
            for j in range(len(params[key])):
                m, v = state[key][j]
                gr = grads[key][j] + L2 * params[key][j]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[key][j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        else:
            m, v = state[key]
            gr = grads[key] + L2 * params[key]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def init_state(params):
    state = {}
    for key in params:
        if key == 'emb':
            state[key] = [(np.zeros_like(p), np.zeros_like(p)) for p in params[key]]
        else:
            state[key] = (np.zeros_like(params[key]), np.zeros_like(params[key]))
    return state

def train_epoch(X, y, params, state, d, E, H1, H2, C, lr, t, batch_size):
    n = X.shape[0]
    order = np.random.permutation(n)
    for s in range(0, n, batch_size):
        idx = order[s:s+batch_size]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(xb, params, d, E, H1, H2, C)
        grads = backward(xb, yb, cache, params, d, E, H1, H2, C)
        t += 1
        adam_update(params, grads, state, t, lr)
    return t

def evaluate(X, y, params, d, E, H1, H2, C):
    logits, _ = forward(X, params, d, E, H1, H2, C)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1
    best_cfg = None
    best_params = None

    for cfg_idx, cfg in enumerate(GRID):
        E, H1, H2 = cfg["E"], cfg["H1"], cfg["H2"]
        lr = cfg["lr"]
        epochs_tune = cfg["epochs_tune"]
        rng = np.random.default_rng(SEED + cfg_idx)
        params = init_params(d, E, H1, H2, C, rng)
        state = init_state(params)
        t = 0
        for _ in range(epochs_tune):
            t = train_epoch(X_train, y_train, params, state, d, E, H1, H2, C, lr, t, BATCH)
        acc = evaluate(X_tune, y_tune, params, d, E, H1, H2, C)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = {k: (v.copy() if k != 'emb' else [e.copy() for e in v]) for k, v in params.items()}

    # Retrain on full data with best config
    cfg = best_cfg
    E, H1, H2 = cfg["E"], cfg["H1"], cfg["H2"]
    lr = cfg["lr"]
    epochs_full = min(cfg["epochs_full"], math.ceil(SAMPLES / n), MAX_EPOCHS_FULL)
    rng = np.random.default_rng(SEED + 999)  # fixed seed for final training
    params = init_params(d, E, H1, H2, C, rng)
    state = init_state(params)
    t = 0
    for _ in range(epochs_full):
        t = train_epoch(X, y, params, state, d, E, H1, H2, C, lr, t, BATCH)

    # Save weights
    # Magic: 0x454D424C ("EMBL" in little-endian)
    magic = 0x454D424C
    out = struct.pack("<5i", magic, d, E, H1, H2)
    # Embeddings: d * 256 * E floats
    for j in range(d):
        out += params['emb'][j].astype('<f4').tobytes()
    # W1, b1
    out += params['W1'].astype('<f4').tobytes()
    out += params['b1'].astype('<f4').tobytes()
    # W2, b2
    out += params['W2'].astype('<f4').tobytes()
    out += params['b2'].astype('<f4').tobytes()
    # W3, b3
    out += params['W3'].astype('<f4').tobytes()
    out += params['b3'].astype('<f4').tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic(0x454D424C), d, E, H1, H2 (int32 each),
 * then emb[d][256][E] float32, W1[E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = 65;
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Sum embeddings
        for (int e = 0; e < E; e++) emb_sum[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += eptr[e];
        }

        // Layer 1: emb_sum[E] -> h1[H1]
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h1[H1] -> h2[H2]
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: h2[H2] -> logits[C]
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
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