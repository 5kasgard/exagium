```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units on per-byte embeddings).
Why: Anomalies (spike, level shift, frequency change) create nonlinear patterns in the 64-byte window that a linear model on byte embeddings cannot fully capture; a small ReLU layer can learn detectors for these patterns while staying very fast at inference (same table lookup + 32*64 multiply-adds).
Failure mode: If validation accuracy does not exceed label-linear's ~0.97, the extra capacity is not helping or overfits; we would see no improvement on dev.
```

```python
"""label-mlp32: one-hidden-layer MLP (32 ReLU) on per-byte embeddings, with class-weighted loss and validation tuning.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for validation tuning
GRID = [
    {"H": 16, "LR": 1e-3, "L2": 1e-4},
    {"H": 16, "LR": 1e-3, "L2": 1e-3},
    {"H": 16, "LR": 3e-3, "L2": 1e-4},
    {"H": 16, "LR": 3e-3, "L2": 1e-3},
    {"H": 32, "LR": 1e-3, "L2": 1e-4},
    {"H": 32, "LR": 1e-3, "L2": 1e-3},
    {"H": 32, "LR": 3e-3, "L2": 1e-4},
    {"H": 32, "LR": 3e-3, "L2": 1e-3},
    {"H": 64, "LR": 1e-3, "L2": 1e-4},
    {"H": 64, "LR": 1e-3, "L2": 1e-3},
    {"H": 64, "LR": 3e-3, "L2": 1e-4},
    {"H": 64, "LR": 3e-3, "L2": 1e-3},
]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types, encoders=None):
    """Apply or fit per-byte encoders. Returns (Z, encoders)."""
    n, d = X.shape
    if encoders is None:
        encoders = []
        for j, t in enumerate(types):
            v = X[:, j].astype(np.float64)
            if t == "ordinal":
                mu, sd = v.mean(), v.std() or 1.0
                encoders.append(("ordinal", mu, sd))
            else:
                vals = np.unique(X[:, j])
                E = np.zeros((256, len(vals)), dtype=np.float32)
                E[vals, np.arange(len(vals))] = 1.0
                encoders.append(("categorical", E))
    Z_parts = []
    for j, enc in enumerate(encoders):
        if enc[0] == "ordinal":
            _, mu, sd = enc
            Z_parts.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
        else:
            _, E = enc
            Z_parts.append(E)
    Z = np.concatenate([Zp[X[:, j]] for j, Zp in enumerate(Z_parts)], axis=1)
    return Z, encoders


def train_model(Ztr, ytr, Zva, yva, C, cfg, rng):
    H, LR, L2 = cfg["H"], cfg["LR"], cfg["L2"]
    n, k = Ztr.shape
    W = H if H else C
    # init
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    # class weights
    c0 = (ytr == 0).sum()
    c1 = (ytr == 1).sum()
    w0 = 1.0
    w1 = c0 / c1 if c1 > 0 else 1.0
    cls_w = np.array([w0, w1], dtype=np.float32)
    best_acc = -1.0
    best_params = None
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            # forward
            a = z @ W1 + b1
            if H:
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = a
            # softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            P = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # weighted gradient
            g = P.copy()
            g[np.arange(len(yy)), yy] -= 1.0
            g *= cls_w[yy][:, None]
            g /= len(yy)
            # backward
            if H:
                gh = g @ W2.T
                gh[a <= 0] = 0.0  # ReLU mask
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
            else:
                grads = [
                    z.T @ g + L2 * W1,
                    g.sum(0)
                ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        a = Zva @ W1 + b1
        if H:
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            logits = a
        pred = logits.argmax(axis=1)
        acc = (pred == yva).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    # fit encoders on full training data
    Z, encoders = encode(X, types, None)
    n = len(y)
    split = int(0.8 * n)
    idx_tr = np.arange(split)
    idx_va = np.arange(split, n)
    Ztr, ytr = Z[idx_tr], y[idx_tr]
    Zva, yva = Z[idx_va], y[idx_va]
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_acc = -1.0
    best_params = None
    for cfg in GRID:
        rng_cfg = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        acc, params = train_model(Ztr, ytr, Zva, yva, C, cfg, rng_cfg)
        sys.stderr.write(f"cfg {cfg} val_acc={acc:.4f}\n")
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    sys.stderr.write(f"best cfg {best_cfg} val_acc={best_acc:.4f}\n")
    # retrain on full data
    rng_full = np.random.default_rng(SEED)
    _, final_params = train_model(Z, y, Z, y, C, best_cfg, rng_full)  # dummy val, but we want full training
    # Actually we should train on full data without validation; reuse train_model but with full data and no early stopping?
    # We'll just do a final training run on full data with the same epochs.
    H = best_cfg["H"]
    W = H if H else C
    W1, b1 = final_params[0], final_params[1]
    if H:
        W2, b2 = final_params[2], final_params[3]
    # Build per-byte lookup tables T
    off = 0
    T = []
    for enc in encoders:
        if enc[0] == "ordinal":
            _, mu, sd = enc
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
        else:
            _, E = enc
        T.append((E @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    # Write weights.bin
    magic = 0x54424C31
    d = X.shape[1]
    out = struct.pack("<4i", magic, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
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