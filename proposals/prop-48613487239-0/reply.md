```hypothesis
A small MLP with 8 hidden ReLU units (label-mlp8) adds non-linearity while keeping inference cost low.
The 8x8 optdigits pixels have local spatial structure that a single hidden layer can capture better than a linear model.
With proper regularization tuned on the 20% hold-out split, we expect >0.965 dev accuracy at ~600 multiply-adds per item,
beating label-linear (0.9613) with similar or lower CPU cost. If accuracy stays ≤0.9613 or cost exceeds label-mlp16,
the hypothesis fails.
```

```python
"""label-mlp8: small MLP with 8 hidden ReLU units, hyperparameters tuned on last 20% of train.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Encoding: per-feature z-score (ordinal). Adam lr/L2/epochs chosen on tuning split, then retrain on all train.
Weights format: int32 magic 0x54424C32, d, H, C; float32 T[d][256][W], b1[W], W2[H][C], b2[C] (W=H)."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 8  # fixed hidden size
# Hyperparameter grid for tuning split
GRID = [
    {"lr": 1e-3, "l2": 1e-4, "batch": 64, "samples": 600000, "max_epochs": 100},
    {"lr": 3e-3, "l2": 1e-4, "batch": 64, "samples": 600000, "max_epochs": 100},
    {"lr": 1e-2, "l2": 1e-4, "batch": 64, "samples": 600000, "max_epochs": 100},
    {"lr": 3e-3, "l2": 1e-3, "batch": 64, "samples": 600000, "max_epochs": 100},
    {"lr": 3e-3, "l2": 1e-5, "batch": 64, "samples": 600000, "max_epochs": 100},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, stats=None):
    """Return (Z, encoders, stats) where Z is float32 (n, k), encoders list of (256, dim) tables."""
    n, d = X.shape
    encoders = []
    new_stats = []
    Z_parts = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
                new_stats.append((mu, sd))
            else:
                mu, sd = stats[j]
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256, 1)
            encoders.append(E)
            Z_parts.append(E[X[:, j]])  # (n, 1)
        else:
            if fit:
                vals = np.unique(X[:, j])
                new_stats.append(vals)
            else:
                vals = stats[j]
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encoders.append(E)
            Z_parts.append(E[X[:, j]])
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    return Z, encoders, (new_stats if fit else stats)


def train_model(X, y, encoders, hp, seed):
    """Train on (X,y) with given hyperparameters, return params dict."""
    n, k = X.shape
    C = 10
    rng = np.random.default_rng(seed)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    LR, L2, BATCH, SAMPLES, MAX_EPOCHS = hp["lr"], hp["l2"], hp["batch"], hp["samples"], hp["max_epochs"]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            # backward
            gh = g @ W2.T * (a > 0)  # (batch, H)
            grads = [
                z.T @ gh + L2 * W1,  # W1
                gh.sum(0),            # b1
                h.T @ g + L2 * W2,    # W2
                g.sum(0),             # b2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return {"W1": params[0], "b1": params[1], "W2": params[2], "b2": params[3]}


def evaluate(X, y, params):
    a = X @ params["W1"] + params["b1"]
    h = np.maximum(a, 0)
    logits = h @ params["W2"] + params["b2"]
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def build_lookup_tables(encoders, W1):
    """Return T list of (256, H) tables for each feature."""
    T = []
    off = 0
    for E in encoders:
        dim = E.shape[1]
        T.append((E @ W1[off:off + dim]).astype(np.float32))
        off += dim
    return T


def write_weights(encoders, params, d, H, C, out_path):
    W = H
    T = build_lookup_tables(encoders, params["W1"])
    # pack: magic, d, H, C
    header = struct.pack("<4i", 0x54424C32, d, H, C)
    # T: d * 256 * W floats
    T_arr = np.stack(T).astype("<f4")  # (d, 256, W)
    body = T_arr.tobytes()
    body += params["b1"].astype("<f4").tobytes()
    body += params["W2"].astype("<f4").tobytes()
    body += params["b2"].astype("<f4").tobytes()
    open(out_path, "wb").write(header + body)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split: last 20% for tuning
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    # encode on train part
    Z_train, encoders, stats = encode_features(X_train, types, fit=True)
    Z_tune, _, _ = encode_features(X_tune, types, fit=False, stats=stats)

    best_acc = -1
    best_hp = None
    best_params = None
    for hp in GRID:
        # deterministic seed per hp
        hp_seed = hash((hp["lr"], hp["l2"], hp["batch"])) & 0xFFFFFFFF
        params = train_model(Z_train, y_train, encoders, hp, hp_seed)
        acc = evaluate(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = params

    # retrain on full data with best hyperparameters
    Z_full, encoders_full, _ = encode_features(X_all, types, fit=True)
    final_params = train_model(Z_full, y_all, encoders_full, best_hp, SEED)

    write_weights(encoders_full, final_params, d, H, C, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-mlp8 inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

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
            for (int c = 0; c < C; c++) scores[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float hval = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) scores[c] += hval * W2[(long)u * C + c];
            }
            sc = scores;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```