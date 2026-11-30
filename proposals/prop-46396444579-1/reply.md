```hypothesis
Family: label-mlp-tuned (1-hidden-layer MLP with per-byte lookup tables, H chosen on tuning split).
Why: optdigits has non-linear pixel interactions; a small hidden layer captures them. The table-based inference (precomputed encoding @ W1) makes cost proportional to d*H + H*C. For H=8, d*H=512 < d*C=640 (linear), so it can be cheaper and more accurate. Tuning H on the last 20% of train.in selects the best capacity/regularization trade-off deterministically.
Failure: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5058.
```
```python
"""label-mlp-tuned: 1-hidden-layer MLP with per-byte lookup tables, H tuned on validation split.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Format: int32 magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; if H: float32 W2[H][C], b2[C] (W=H if H else C)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [4, 8, 12, 16]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_enc(X, types):
    """Return list of (256, feat_dim) encoding matrices per position, and total feat_dim k."""
    enc, off = [], 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        off += E.shape[1]
    return enc, off


def encode_batch(X, enc):
    """X: (n, d) uint8 -> Z: (n, k) float32 using precomputed enc."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_val_split(X, y, val_frac=0.2):
    n = X.shape[0]
    split = int(n * (1 - val_frac))
    return X[:split], y[:split], X[split:], y[split:]


def softmax_grad(logits, y):
    """logits (n,C), y (n,) -> grad (n,C) float32."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def run_training(X, y, H, C, enc, k, rng, epochs, batch, lr, l2):
    """Train on (X,y) with given H, return params (W1,b1,W2,b2)."""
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
    Z = encode_batch(X, enc)
    n = Z.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)  # (b,C)
                gh = (g @ W2.T) * (a > 0)     # (b,H)
                grads = [
                    z.T @ gh + l2 * W1,       # W1
                    gh.sum(0),                # b1
                    h.T @ g + l2 * W2,        # W2
                    g.sum(0),                 # b2
                ]
            else:
                logits = z @ W1 + b1
                g = softmax_grad(logits, yy)
                grads = [
                    z.T @ g + l2 * W1,
                    g.sum(0),
                ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(X, y, params, H, C, enc):
    Z = encode_batch(X, enc)
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = X.shape[1]

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, 0.2)

    # Build encodings on training split
    enc_tr, k = build_enc(X_tr, types)
    rng = np.random.default_rng(SEED)

    # Epochs for tuning (use same sample budget formula)
    tune_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))

    best_H, best_acc = 0, -1.0
    for H in H_CANDIDATES:
        rng_tune = np.random.default_rng(SEED + H)  # deterministic per H
        params = run_training(X_tr, y_tr, H, C, enc_tr, k, rng_tune, tune_epochs, BATCH, LR, L2)
        acc = accuracy(X_val, y_val, params, H, C, enc_tr)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Retrain on all data with best_H
    enc_all, k_all = build_enc(X, types)
    rng_final = np.random.default_rng(SEED)
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    params = run_training(X, y, best_H, C, enc_all, k_all, rng_final, final_epochs, BATCH, LR, L2)

    # Build lookup tables T[j][v] = enc_all[j][v] @ W1[off:off+feat_dim]
    W1, b1 = params[0], params[1]
    W = best_H if best_H else C
    T_list = []
    off = 0
    for E in enc_all:
        feat_dim = E.shape[1]
        Tj = E @ W1[off:off + feat_dim]  # (256, W)
        T_list.append(Tj.astype(np.float32))
        off += feat_dim

    # Pack weights
    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += np.stack(T_list).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if best_H:
        W2, b2 = params[2], params[3]
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W];
 * if H: float32 W2[H][C], b2[C] (W = H if H else C). */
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