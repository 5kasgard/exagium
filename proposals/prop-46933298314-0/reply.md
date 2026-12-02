```hypothesis
Propose label-mlp-tuned: a one-hidden-layer MLP (ReLU) with hyperparameters (hidden size 4/8/16, LR, L2) chosen on the tuning split (last 20% of train.in). The 8x8 optdigits pixels have local spatial interactions that a small MLP can capture better than a linear model, while staying faster than label-mlp16. If dev accuracy ≤ 0.965 or inference cost > 2× label-linear, the hypothesis fails.
```

```python
"""label-mlp-tuned: one-hidden-layer ReLU MLP with hyperparameter search on tuning split.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports same table format as label-linear (magic 0x54424C31) so infer.c is shared."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES, MAX_EPOCHS = 600000, 100
BATCH = 64

# Hyperparameter grid to search on the tuning split
GRID = [
    {"H": 4, "LR": 1e-3, "L2": 1e-4},
    {"H": 4, "LR": 3e-3, "L2": 1e-4},
    {"H": 4, "LR": 1e-3, "L2": 1e-3},
    {"H": 4, "LR": 3e-3, "L2": 1e-3},
    {"H": 8, "LR": 1e-3, "L2": 1e-4},
    {"H": 8, "LR": 3e-3, "L2": 1e-4},
    {"H": 8, "LR": 1e-3, "L2": 1e-3},
    {"H": 8, "LR": 3e-3, "L2": 1e-3},
    {"H": 16, "LR": 1e-3, "L2": 1e-4},
    {"H": 16, "LR": 3e-3, "L2": 1e-4},
    {"H": 16, "LR": 1e-3, "L2": 1e-3},
    {"H": 16, "LR": 3e-3, "L2": 1e-3},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types, fit_idx=None):
    """Return list of encoding matrices E_j (256 x width) and fitted params for ordinal."""
    n, d = X.shape
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit_idx is not None:
                v_fit = v[fit_idx]
            else:
                v_fit = v
            mu, sd = v_fit.mean(), v_fit.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[fit_idx, j] if fit_idx is not None else X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def apply_enc(X, enc):
    """X (n,d) -> Z (n, total_width) using list of enc matrices."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_mlp(Z, y, C, H, LR, L2, epochs, rng):
    n, k = Z.shape
    W = H
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0),
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(Z, y, params):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(card, enc, params, H):
    """Serialize to the table format: magic, d, H, C, T[d][256][W], b1[W], W2[H][C], b2[C]."""
    d = card["input"]["bytes"]
    C = card["classes"]
    W = H if H else C
    W1, b1, W2, b2 = params
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_sz = int(0.2 * n)
    train_idx = np.arange(n - tune_sz)
    tune_idx = np.arange(n - tune_sz, n)

    # Fit encoders on training split only
    enc_train = encode(X, card["input"]["types"], fit_idx=train_idx)
    Z_train = apply_enc(X[train_idx], enc_train)
    Z_tune = apply_enc(X[tune_idx], enc_train)
    y_train, y_tune = y[train_idx], y[tune_idx]

    C = card["classes"]
    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        H, LR, L2 = cfg["H"], cfg["LR"], cfg["L2"]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
        rng = np.random.default_rng(SEED)
        params = train_mlp(Z_train, y_train, C, H, LR, L2, epochs, rng)
        acc = evaluate(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, params

    # Retrain on full data with best config
    enc_full = encode(X, card["input"]["types"])  # fit on all
    Z_full = apply_enc(X, enc_full)
    H, LR, L2 = best_cfg["H"], best_cfg["LR"], best_cfg["L2"]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    final_params = train_mlp(Z_full, y, C, H, LR, L2, epochs, rng)

    out = pack_weights(card, enc_full, final_params, H)
    open(sys.argv[4], "wb").write(out)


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