```hypothesis
We propose a tuned one-hidden-layer MLP (label-mlp-tuned) that automatically selects hidden size, learning rate, and L2 regularization on the tuning split (last 20% of train.in). The MLP captures nonlinear interactions between the 16 context bytes, which a linear model cannot. On this character prediction task, such interactions (e.g., bigrams) are crucial for accuracy. If the tuned MLP does not beat label-linear (0.3375), it would indicate that the task is predominantly linear or that our hyperparameter search space is insufficient.
```

```python
"""Tuned one-hidden-layer MLP for label tasks with fixed-size byte items.
Chooses hyperparameters on the tuning split (last 20% of train.in), then trains on all data.
Exports weights in the same format as label-linear/label-mlp16 (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

# Fixed training constants
SEED_BASE = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid to search
CONFIGS = [
    {"H": 32, "lr": 1e-3, "l2": 1e-4},
    {"H": 64, "lr": 1e-3, "l2": 1e-4},
    {"H": 128, "lr": 1e-3, "l2": 1e-4},
    {"H": 32, "lr": 3e-3, "l2": 1e-4},
    {"H": 64, "lr": 3e-3, "l2": 1e-4},
    {"H": 128, "lr": 3e-3, "l2": 1e-4},
    {"H": 64, "lr": 1e-3, "l2": 1e-3},
    {"H": 64, "lr": 3e-3, "l2": 1e-3},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, card):
    """Return list of encoding matrices (256 x V_j) and the concatenated feature matrix Z."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return enc, Z


def init_params(k, H, C, rng):
    """Initialize parameters for MLP (or linear if H=0)."""
    if H:
        # He initialization for ReLU
        W1 = (rng.normal(0, math.sqrt(2.0 / k), (k, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        return [W1, b1]


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def forward(z, params, H, C):
    """Compute logits from input z."""
    if H:
        a = z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
    else:
        logits = z @ params[0] + params[1]
    return logits


def predict(z, params, H, C):
    logits = forward(z, params, H, C)
    return np.argmax(logits, axis=1)


def train_model(Z_train, y_train, Z_val, y_val, H, lr, l2, epochs, seed):
    """Train on (Z_train, y_train), evaluate on (Z_val, y_val). Return (val_acc, params)."""
    n, k = Z_train.shape
    C = int(y_train.max()) + 1
    rng = np.random.default_rng(seed)
    params = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]

            if H:
                a = z @ params[0] + params[1]
                h = np.maximum(a, 0)
                logits = h @ params[2] + params[3]
                g = softmax_grad(logits, yy)
                gh = (g @ params[2].T) * (a > 0)
                grads = [
                    z.T @ gh + l2 * params[0],
                    gh.sum(0),
                    h.T @ g + l2 * params[2],
                    g.sum(0),
                ]
            else:
                logits = z @ params[0] + params[1]
                g = softmax_grad(logits, yy)
                grads = [
                    z.T @ g + l2 * params[0],
                    g.sum(0),
                ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    val_pred = predict(Z_val, params, H, C)
    val_acc = (val_pred == y_val).mean()
    return val_acc, params


def export_weights(enc, params, H, C, d, out_path):
    """Write weights in the standard table format."""
    W = H if H else C
    # Compute T = enc @ W1 for each position
    T_list = []
    off = 0
    for E in enc:
        T_list.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list)  # shape (d, 256, W)
    b1 = params[1].astype(np.float32)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2 = params[2].astype("<f4").tobytes()
        b2 = params[3].astype("<f4").tobytes()
        out += W2 + b2
    open(out_path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # Encode using full training data (to capture all possible byte values)
    enc, Z = encode_features(X, card)
    n = len(X)

    # Split: last 20% for tuning
    val_start = int(0.8 * n)
    train_idx = np.arange(val_start)
    val_idx = np.arange(val_start, n)
    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_val, y_val = Z[val_idx], y[val_idx]

    best_acc = -1.0
    best_params = None
    best_H = 0

    for i, cfg in enumerate(CONFIGS):
        H = cfg["H"]
        lr = cfg["lr"]
        l2 = cfg["l2"]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
        seed = SEED_BASE + i
        acc, params = train_model(Z_train, y_train, Z_val, y_val, H, lr, l2, epochs, seed)
        print(f"Config {i}: H={H}, lr={lr}, l2={l2} -> val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_H = H

    print(f"Best config: H={best_H}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # Use a fixed seed for final training
    _, final_params = train_model(Z, y, Z, y, best_H,  # dummy val, not used
                                  CONFIGS[[c["H"] for c in CONFIGS].index(best_H)]["lr"],
                                  CONFIGS[[c["H"] for c in CONFIGS].index(best_H)]["l2"],
                                  epochs_full, SEED_BASE + 100)
    # Actually we need the exact lr/l2 from best config. Let's retrieve it.
    best_cfg = next(c for c in CONFIGS if c["H"] == best_H)
    _, final_params = train_model(Z, y, Z, y, best_H, best_cfg["lr"], best_cfg["l2"], epochs_full, SEED_BASE + 100)

    export_weights(enc, final_params, best_H, C, d, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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