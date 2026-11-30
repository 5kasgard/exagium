```hypothesis
We propose a tuned one-hidden-layer MLP (family "label-mlp-tuned") that selects hidden size and learning rate on the tuning split (last 20% of train.in). The task likely benefits from nonlinear interactions between the 16 context bytes, which a hidden ReLU layer can capture. If it fails to beat label-linear (0.3375), it suggests either the data size is too small for nonlinear models to generalize or the hyperparameter search space is insufficient.
```

```python
"""Tuned one-hidden-layer MLP for label tasks with fixed-size byte items.
Chooses hidden size and learning rate on the tuning split (last 20% of train.in),
then trains on all data. Exports weights in the same table format as label-linear."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (same as label-linear)
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MASTER_SEED = 42

# Hyperparameter grid
H_VALS = [16, 32, 64, 128]
LR_VALS = [1e-3, 3e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x num_unique_j) and offsets."""
    d = X.shape[1]
    enc = []
    num_unique = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            num_unique.append(256)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            num_unique.append(len(vals))
    offsets = np.cumsum([0] + num_unique[:-1])
    return enc, offsets, num_unique


def encode_data(X, enc, offsets, num_unique):
    """Convert X (n, d) to Z (n, k) using one-hot encodings."""
    n, d = X.shape
    k = sum(num_unique)
    Z = np.empty((n, k), dtype=np.float32)
    for j in range(d):
        off = offsets[j]
        sz = num_unique[j]
        Z[:, off:off+sz] = enc[j][X[:, j]]
    return Z


def train_model(Z, y, H, LR, seed):
    """Train on given data, return params (W1, b1, [W2, b2])."""
    n, k = Z.shape
    C = 65
    rng = np.random.default_rng(seed)
    if H:
        W = H
        W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(W, np.float32)
        W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = C
        W1 = np.zeros((k, W), np.float32)
        b1 = np.zeros(W, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ params[0] + params[1]
                h = np.maximum(a, 0)
                logits = h @ params[2] + params[3]
                logits -= logits.max(axis=1, keepdims=True)
                P = np.exp(logits)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                gh = g @ params[2].T
                gh[a <= 0] = 0
                grad_W1 = z.T @ gh + L2 * params[0]
                grad_b1 = gh.sum(0)
                grad_W2 = h.T @ g + L2 * params[2]
                grad_b2 = g.sum(0)
                grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                logits = z @ params[0] + params[1]
                logits -= logits.max(axis=1, keepdims=True)
                P = np.exp(logits)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grad_W1 = z.T @ g + L2 * params[0]
                grad_b1 = g.sum(0)
                grads = [grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def predict(Z, params, H):
    """Return predicted class indices for Z."""
    if H:
        a = Z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
    else:
        logits = Z @ params[0] + params[1]
    return logits.argmax(axis=1).astype(np.uint8)


def evaluate(Z, y, params, H):
    pred = predict(Z, params, H)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Build encoding on full data (deterministic)
    enc, offsets, num_unique = build_encoding(X, types)
    Z = encode_data(X, enc, offsets, num_unique)

    # Split: last 20% for tuning
    split = int(0.8 * n)
    Z_train, y_train = Z[:split], y[:split]
    Z_val, y_val = Z[split:], y[split:]

    # Grid search
    best_acc = -1.0
    best_H = 0
    best_LR = LR_VALS[0]
    print(f"Grid search on {len(y_train)} train / {len(y_val)} val", file=sys.stderr)
    for H in H_VALS:
        for LR in LR_VALS:
            # Deterministic seed per configuration
            seed = MASTER_SEED + H * 1000 + int(LR * 10000)
            params = train_model(Z_train, y_train, H, LR, seed)
            acc = evaluate(Z_val, y_val, params, H)
            print(f"  H={H} LR={LR:.4f} -> val acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_LR = LR

    print(f"Best: H={best_H} LR={best_LR:.4f} (val acc={best_acc:.4f})", file=sys.stderr)

    # Final training on all data
    final_seed = 1
    final_params = train_model(Z, y, best_H, best_LR, final_seed)

    # Build lookup tables T (d, 256, W) where W = best_H if best_H>0 else C
    W = best_H if best_H else C
    T_list = []
    for j in range(d):
        off = offsets[j]
        sz = num_unique[j]
        W1_j = final_params[0][off:off+sz, :]   # (sz, W)
        T_j = enc[j] @ W1_j                     # (256, W)
        T_list.append(T_j)
    T = np.stack(T_list, axis=0).astype("<f4")   # (d, 256, W)

    # Write weights.bin
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T.tobytes()
    out += final_params[1].astype("<f4").tobytes()   # b1
    if best_H:
        out += final_params[2].astype("<f4").tobytes()   # W2
        out += final_params[3].astype("<f4").tobytes()   # b2
    open(sys.argv[4], "wb").write(out)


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