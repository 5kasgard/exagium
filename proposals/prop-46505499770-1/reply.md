```hypothesis
We propose a small MLP with one hidden layer of 8 ReLU units (family label-mlp8). The optdigits dataset has 64 ordinal pixel features; a tiny nonlinear model can capture interactions between pixels that a linear model misses, while keeping inference cost low due to the small hidden size. If dev accuracy does not exceed label-linear's 0.9613, or if instructions per item exceed label-linear's 5058, the hypothesis fails.
```

```python
"""label-mlp8: small MLP with one hidden layer of 8 ReLU units for optdigits.
Hyperparameters chosen on the last 20% of train.in (tuning split), then trained on all train.
Deterministic, single-threaded, stdlib + numpy only."""
import json, math, os, struct, sys

import numpy as np

# Force single-threaded BLAS
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100
BATCH = 64

# Hyperparameter grid for tuning
HIDDEN_SIZES = [8, 16]
LEARNING_RATES = [1e-3, 3e-3]
L2_VALS = [1e-4]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def prepare_encodings(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and total encoded dim."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            enc.append(E)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode_dataset(X, enc):
    """Concatenate per-feature encodings for all samples."""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """Gradient of cross-entropy w.r.t. logits."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def train_eval(Z_tr, y_tr, Z_val, y_val, k, H, C, lr, l2, epochs, seed):
    """Train on Z_tr, evaluate on Z_val. Return (val_acc, params)."""
    rng = np.random.default_rng(seed)
    W = H if H else C
    # He initialization for ReLU
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + l2 * W1,
                    gh.sum(0),
                    h.T @ g + l2 * W2,
                    g.sum(0)
                ]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    if H:
        a_val = Z_val @ W1 + b1
        h_val = np.maximum(a_val, 0)
        logits = h_val @ W2 + b2
    else:
        logits = Z_val @ W1 + b1
    preds = logits.argmax(axis=1)
    val_acc = (preds == y_val).mean()
    return val_acc, params


def pack_weights(card, enc, params, H, C):
    """Serialize weights into the table format (magic, d, H, C, T, b1, [W2, b2])."""
    d = card["input"]["bytes"]
    W = H if H else C
    off = 0
    T = []
    for E in enc:
        dim = E.shape[1]
        T.append((E @ params[0][off:off + dim]).astype("<f4"))
        off += dim
    T_arr = np.stack(T)  # (d, 256, W)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T_arr.tobytes()
    out += params[1].astype("<f4").tobytes()  # b1
    if H:
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    return out


def main():
    card = json.load(open(sys.argv[1]))
    train_in, train_key, weights_out = sys.argv[2], sys.argv[3], sys.argv[4]

    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]

    # Split: last 20% for tuning
    tune_size = int(0.2 * n)
    tr_idx = np.arange(n - tune_size)
    val_idx = np.arange(n - tune_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Encodings on training split for tuning
    enc_tr = prepare_encodings(X_tr, types)
    Z_tr = encode_dataset(X_tr, enc_tr)
    Z_val = encode_dataset(X_val, enc_tr)
    k = Z_tr.shape[1]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for H in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            for l2 in L2_VALS:
                seed = SEED + H * 1000 + int(lr * 1e6) + int(l2 * 1e6)
                val_acc, params = train_eval(Z_tr, y_tr, Z_val, y_val, k, H, C, lr, l2, epochs, seed)
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_cfg = (H, lr, l2)
                    best_params = params

    print(f"Best tuning config: H={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val_acc={best_acc:.4f}")

    # Retrain on full dataset with best config
    H, lr, l2 = best_cfg
    enc_full = prepare_encodings(X, types)
    Z_full = encode_dataset(X, enc_full)
    k_full = Z_full.shape[1]
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    seed_full = SEED + 9999  # distinct seed for final training
    rng = np.random.default_rng(seed_full)
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (k_full, W)) * math.sqrt(6.0 / k_full)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs_full):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + l2 * W1,
                    gh.sum(0),
                    h.T @ g + l2 * W2,
                    g.sum(0)
                ]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack and write weights
    weights = pack_weights(card, enc_full, params, H, C)
    open(weights_out, "wb").write(weights)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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