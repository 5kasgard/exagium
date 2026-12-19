```hypothesis
Propose label-mlp32: a one-hidden-layer MLP with 32 ReLU units, per-byte z-score encoding, trained with Adam on the 80/20 tuning split. The non-linearity should capture frequency-shift anomalies better than linear models, while 32 units keep inference at ~2k FLOPs/item (64*32 + 32*2). If dev accuracy does not exceed label-linear by ≥0.5%, the extra complexity is not justified.
```

```python
"""label-mlp32: one-hidden-layer MLP (32 ReLU units) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, stdlib + numpy only.
Encodes each byte position with z-score (ordinal). Searches hyperparams on last 20% of train.in,
then retrains on all data. Exports weights in the same lookup-table format as label-linear:
magic 0x54424C31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
SAMPLES = 600000

# Hyperparameter grid to evaluate on the tuning split
GRID = [
    {"H": 16, "LR": 1e-3, "L2": 1e-4},
    {"H": 32, "LR": 1e-3, "L2": 1e-4},
    {"H": 32, "LR": 3e-3, "L2": 1e-4},
    {"H": 64, "LR": 1e-3, "L2": 1e-4},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x k_j) and total_k."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode_dataset(X, enc):
    """X (n, d) -> Z (n, total_k) by concatenating E_j[X[:,j]]."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """logits (n, C), y (n,) -> gradient (n, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def evaluate_accuracy(X, y, enc, params, H, C):
    Z = encode_dataset(X, enc)
    if H:
        W1, b1, W2, b2 = params
        h = np.maximum(Z @ W1 + b1, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, enc, H, C, LR, L2, seed):
    """Train on (X_tr, y_tr), validate on (X_val, y_val). Return (params, best_val_acc)."""
    rng = np.random.default_rng(seed)
    Z_tr = encode_dataset(X_tr, enc)
    n, k = Z_tr.shape
    W = H if H else C

    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    patience_counter = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            if H:
                W1, b1, W2, b2 = params
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0),
                ]
            else:
                W1, b1 = params
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_acc = evaluate_accuracy(X_val, y_val, enc, params, H, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # 80/20 split by file order (last 20% is tuning)
    n = len(X)
    val_size = n // 5
    tr_size = n - val_size
    X_tr, X_val = X[:tr_size], X[tr_size:]
    y_tr, y_val = y[:tr_size], y[tr_size:]

    # Build encoding on training split only
    enc = build_encoding(X_tr, card["input"]["types"])

    # Grid search
    best_config = None
    best_val_acc = -1.0
    best_params = None
    for i, cfg in enumerate(GRID):
        params, val_acc = train_model(
            X_tr, y_tr, X_val, y_val, enc,
            cfg["H"], C, cfg["LR"], cfg["L2"], SEED + i + 1
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = cfg
            best_params = params

    # Retrain on full dataset with best config
    enc_full = build_encoding(X, card["input"]["types"])
    final_params, _ = train_model(
        X, y, X_val, y_val, enc_full,  # validation set unused in final training (early stopping still uses it)
        best_config["H"], C, best_config["LR"], best_config["L2"], SEED + 100
    )

    # Build lookup tables T_j = E_j @ W1_slice
    H = best_config["H"]
    W = H if H else C
    if H:
        W1, b1, W2, b2 = final_params
    else:
        W1, b1 = final_params
        W2 = b2 = None

    off = 0
    T_list = []
    for E in enc_full:
        k_j = E.shape[1]
        T_list.append((E.astype(np.float32) @ W1[off:off + k_j]).astype(np.float32))
        off += k_j

    # Pack weights
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack(T_list).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp32 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; if H: W2[H][C], b2[C] (W=H if H>0 else C).
 * Validates weights size; never reads past buffers; single-threaded, libc+libm only. */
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
        } else {
            for (int c = 0; c < C; c++) sc[c] = acc[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```