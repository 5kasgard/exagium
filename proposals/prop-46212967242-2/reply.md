```hypothesis
Family: label-mlp-tuned (one-hidden-layer MLP with per-position one-hot encoding, hidden size tuned on validation split).
Why: The next-character task benefits from modeling interactions between context positions. A linear model (label-linear) cannot capture these. A small MLP with sufficient hidden units (e.g., 128) and proper regularization should improve accuracy. The validation split (last 20% of train) allows selecting hyperparameters (H, LR, L2, epochs) to avoid overfitting.
Failure condition: If dev accuracy does not exceed label-linear's 0.3375, the task may be predominantly linear or the model capacity/regularization insufficient.
```

```python
"""label-mlp-tuned: one-hidden-layer MLP with per-position one-hot encoding.
Hyperparameters (H, LR, L2, epochs) chosen on last 20% of train.in, then retrained on all data.
Exports weights in the same format as label-linear (magic 0x54424C31, d, H, C, T, b1, W2, b2)."""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid to search on the tuning split
GRID = [
    {"H": 64, "LR": 1e-3, "L2": 1e-4},
    {"H": 64, "LR": 3e-3, "L2": 1e-4},
    {"H": 128, "LR": 1e-3, "L2": 1e-4},
    {"H": 128, "LR": 3e-3, "L2": 1e-4},
    {"H": 256, "LR": 1e-3, "L2": 1e-4},
    {"H": 256, "LR": 3e-3, "L2": 1e-4},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_data(X, card, encoders=None):
    """X: (n, d) uint8. Returns Z (n, K) float32 and encoders list."""
    n, d = X.shape
    if encoders is None:
        encoders = []
        for j in range(d):
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encoders.append(E)
    Z_parts = [encoders[j][X[:, j]] for j in range(d)]
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    return Z, encoders

def init_params(k, H, C, rng):
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        return [W1, b1]

def softmax_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient (batch, C) float32."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def forward(params, z, H):
    if H:
        a = z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
        return logits, a, h
    else:
        logits = z @ params[0] + params[1]
        return logits, None, None

def backward(params, z, y, a, h, H, L2):
    logits, _, _ = forward(params, z, H)
    g = softmax_grad(logits, y)
    if H:
        gh = (g @ params[2].T) * (a > 0)
        grads = [
            z.T @ gh + L2 * params[0],
            gh.sum(0),
            h.T @ g + L2 * params[2],
            g.sum(0)
        ]
    else:
        grads = [
            z.T @ g + L2 * params[0],
            g.sum(0)
        ]
    return grads

def accuracy(params, Z, y, H):
    logits, _, _ = forward(params, Z, H)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(Z, y, H, LR, L2, rng, epochs):
    n, k = Z.shape
    C = 65
    params = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, a, h = forward(params, z, H)
            grads = backward(params, z, yy, a, h, H, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def build_T(encoders, W1, H):
    """Build per-position lookup tables T[j] of shape (256, W) where W = H if H>0 else C."""
    W = H if H else 65
    off = 0
    T = []
    for E in encoders:
        num_unique = E.shape[1]
        T.append((E @ W1[off:off + num_unique]).astype(np.float32))
        off += num_unique
    return np.stack(T)  # (d, 256, W)

def save_weights(card, d, H, C, T, b1, W2, b2, path):
    W = H if H else C
    magic = 0x54424C31
    header = struct.pack("<4i", magic, d, H, C)
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        body += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]

    # Encode using all training data (to match final encoding)
    Z_all, encoders = encode_data(X, card)

    # Split: last 20% for tuning
    n = len(y)
    split = int(0.8 * n)
    Z_train, Z_val = Z_all[:split], Z_all[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1
    best_params = None
    best_H = 0
    best_cfg = None

    for idx, cfg in enumerate(GRID):
        H = cfg["H"]
        LR = cfg["LR"]
        L2 = cfg["L2"]
        rng = np.random.default_rng(SEED + idx)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train)))
        params = train_model(Z_train, y_train, H, LR, L2, rng, epochs)
        acc = accuracy(params, Z_val, y_val, H)
        print(f"Config {idx}: H={H}, LR={LR}, L2={L2} -> val acc={acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_H = H
            best_cfg = cfg

    print(f"Best config: {best_cfg} with val acc={best_acc:.4f}", flush=True)

    # Retrain on all data with best config
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(Z_all, y, best_H, best_cfg["LR"], best_cfg["L2"], rng, epochs)

    # Build lookup tables
    W = best_H if best_H else C
    T = build_T(encoders, final_params[0], best_H)
    b1 = final_params[1].astype(np.float32)
    if best_H:
        W2 = final_params[2].astype(np.float32)
        b2 = final_params[3].astype(np.float32)
    else:
        W2 = None
        b2 = None

    save_weights(card, d, best_H, C, T, b1, W2, b2, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-mlp-tuned inference: identical to label-linear infer.c but supports H>0.
 * Reads weights.bin (magic 0x54424C31, d, H, C, T[d][256][W], b1[W], W2[H][C], b2[C]).
 * For each input record (d bytes), computes logits and outputs argmax class as one byte. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```