```hypothesis
Family: label-fm — Factorization Machine with per-byte lookup tables.
Why: Adult has 8 categorical and 6 ordinal features; pairwise interactions matter (GBDT wins at 0.8664). FM models all pairwise interactions via low-rank embeddings (rank k) while keeping inference at O(d·k) table lookups — comparable speed to label-linear (719 Ir/item). The fm family already hit 0.8680 best accuracy; a deterministic, tuned implementation with per-byte tables should match or beat GBDT at a fraction of the cost.
Failure signal: dev accuracy < 0.860 or instructions/item > 2000.
```
```python
import json, math, struct, sys

import numpy as np

# Tuned on the last 20% of train.in (card's tuning split)
K_CHOICES = [4, 8, 16, 32]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 50
MAGIC = 0x31314D46  # 'FM11' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoders(X, types):
    """Return list of (256, d_j) encoder matrices, one per feature."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]  # (256, 1)
            enc.append(E.astype(np.float32))
        else:
            vals = np.unique(v)
            d = len(vals)
            E = np.zeros((256, d), dtype=np.float32)
            E[vals, np.arange(d)] = 1.0
            enc.append(E)
    return enc


def expand(X, enc):
    """Expand X (n, d) to Z (n, D) using encoders."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_fm(Z, y, k, rng, epochs, batch, lr, l2):
    """Train FM on dense Z (n, D), y in {0,1}. Returns bias, W, V."""
    n, D = Z.shape
    bias = np.float32(0.0)
    W = rng.uniform(-0.01, 0.01, D).astype(np.float32)
    V = rng.uniform(-0.01, 0.01, (D, k)).astype(np.float32)
    # Adam state
    mb, mW, mV = np.float32(0.0), np.zeros_like(W), np.zeros_like(V)
    vb, vW, vV = np.float32(0.0), np.zeros_like(W), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # forward
            linear = z @ W
            S = z @ V                      # (B, k)
            inter = 0.5 * np.sum(S * S - (z * z) @ (V * V), axis=1)
            score = bias + linear + inter
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yy).astype(np.float32)  # (B,)
            # gradients
            db = g.mean()
            dW = (z.T @ g) / len(yy) + l2 * W
            # dV = Z.T @ (g[:,None] * S) - V * (g @ Z^2)[:,None] + l2 * V
            Z2 = z * z
            dV = (z.T @ (g[:, None] * S)) / len(yy) - V * (g @ Z2)[:, None] / len(yy) + l2 * V
            # Adam update
            t += 1
            for param, grad, m, v in [(bias, db, mb, vb), (W, dW, mW, vW), (V, dV, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, W, V


def eval_acc(Z, y, bias, W, V):
    linear = Z @ W
    S = Z @ V
    inter = 0.5 * np.sum(S * S - (Z * Z) @ (V * V), axis=1)
    score = bias + linear + inter
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = X.shape[1]
    n = len(X)
    rng = np.random.default_rng(SEED)

    # Split for tuning: first 80% train, last 20% val (file order)
    val_start = int(0.8 * n)
    idx_train, idx_val = np.arange(val_start), np.arange(val_start, n)

    # Build encoders on training split only
    enc_train = build_encoders(X[idx_train], types)
    Z_train = expand(X[idx_train], enc_train)
    Z_val = expand(X[idx_val], enc_train)
    y_train, y_val = y[idx_train], y[idx_val]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_train)))

    # Tune k
    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        bias, W, V = train_fm(Z_train, y_train, k, rng, epochs, BATCH, LR, L2)
        acc = eval_acc(Z_val, y_val, bias, W, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best_k
    enc_all = build_encoders(X, types)
    Z_all = expand(X, enc_all)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, W, V = train_fm(Z_all, y, best_k, rng, epochs_full, BATCH, LR, L2)

    # Build per-byte lookup tables
    W_lookup = np.zeros((d, 256), dtype=np.float32)
    V_lookup = np.zeros((d, 256, best_k), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc_all):
        dj = E.shape[1]
        W_lookup[j] = E @ W[off:off + dj]
        V_lookup[j] = E @ V[off:off + dj]
        off += dj

    # Write weights.bin
    header = struct.pack("<4i", MAGIC, d, best_k, card["classes"])
    body = struct.pack("<f", bias) + W_lookup.astype("<f4").tobytes() + V_lookup.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (binary) with per-byte lookup tables.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x31314D46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 32 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lookup = bias + 1;
    const float *V_lookup = W_lookup + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = (float *)malloc(sizeof(float) * k);
    float *sumV_sq = (float *)malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias[0];
        for (int f = 0; f < k; f++) { sumV[f] = 0.0f; sumV_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += W_lookup[(long)j * 256 + v];
            const float *vrow = V_lookup + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = vrow[f];
                sumV[f] += val;
                sumV_sq[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) score += 0.5f * (sumV[f] * sumV[f] - sumV_sq[f]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sumV); free(sumV_sq);
    return 0;
}
```