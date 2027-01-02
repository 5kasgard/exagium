```hypothesis
Factorization Machine (FM) with binary cross-entropy captures pairwise feature interactions efficiently via low-rank latent vectors (D=8). Adult's mixed ordinal/categorical tabular data benefits from interactions (e.g., education×occupation). FM is faster than GBDT (O(D·d) vs tree traversal) and more expressive than linear. If dev accuracy ≤0.866 or Ir/item >5000, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes ordinal z-scored, categorical one-hot over training values.
Trains FM with latent dim D chosen on last 20% of train, then refits on all data. Adam lr 1e-2, L2 1e-4, batch 64.
Exports per-byte lookup tables: magic 0x464D31, d, D; float32 w0, then for each column j and byte v:
linear_contrib, inter_contrib[D], inter_contrib_sq."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 50
D_CANDIDATES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encodings(X, types):
    """Return list of encoding matrices E_j (256 x f_j) and feature index ranges."""
    enc = []
    idx = 0
    ranges = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
            f = 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            f = len(vals)
        enc.append(E)
        ranges.append((idx, idx + f))
        idx += f
    return enc, ranges


def fm_forward(Z, w0, w, V, D):
    """Return logits for binary classification."""
    linear = w0 + Z @ w
    S = Z @ V                     # (n, D)
    sum_sq = (Z**2) @ (V**2)      # (n,)
    inter = 0.5 * (np.sum(S**2, axis=1) - sum_sq)
    return linear + inter


def fm_gradients(Z, y, w0, w, V, D, L2):
    """Return gradients for w0, w, V."""
    n = Z.shape[0]
    logits = fm_forward(Z, w0, w, V, D)
    p = 1.0 / (1.0 + np.exp(-logits))
    grad = (p - y).astype(np.float32)  # (n,)
    # linear gradients
    g_w0 = grad.mean()
    g_w = (Z.T @ grad) / n + L2 * w
    # interaction gradients
    S = Z @ V
    # dV = (Z.T @ (grad[:, None] * S)) - ((Z**2).T @ (grad[:, None] * V)) + L2 * V
    g_V = (Z.T @ (grad[:, None] * S) - (Z**2).T @ (grad[:, None] * V)) / n + L2 * V
    return g_w0, g_w.astype(np.float32), g_V.astype(np.float32)


def train_fm(Z, y, D, rng, idx_train, idx_val, epochs):
    k = Z.shape[1]
    w0 = 0.0
    w = np.zeros(k, np.float32)
    V = (rng.normal(0, 0.01, (k, D))).astype(np.float32)
    # Adam state
    params = [w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(idx_train))
        for s in range(0, len(idx_train), BATCH):
            batch_idx = idx_train[order[s:s+BATCH]]
            z, yy = Z[batch_idx], y[batch_idx]
            g_w0, g_w, g_V = fm_gradients(z, yy, w0, w, V, D, L2)
            # Adam updates
            t += 1
            # w0
            w0 -= LR * g_w0
            # w and V
            for i, (p, gr) in enumerate(zip(params, [g_w, g_V])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    logits_val = fm_forward(Z[idx_val], w0, w, V, D)
    preds = (logits_val > 0).astype(np.int64)
    acc = (preds == y[idx_val]).mean()
    return w0, w, V, acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = X.shape[1]

    enc, ranges = build_encodings(X, types)
    k = sum(E.shape[1] for E in enc)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    n = X.shape[0]
    split = int(n * 0.8)
    idx_train = np.arange(split)
    idx_val = np.arange(split, n)

    rng = np.random.default_rng(SEED)
    best_D, best_acc = D_CANDIDATES[0], -1.0
    for D in D_CANDIDATES:
        _, _, _, acc = train_fm(Z, y, D, rng, idx_train, idx_val,
                                min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_train))))
        if acc > best_acc:
            best_acc, best_D = acc, D

    # Retrain on all data with best_D
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V, _ = train_fm(Z, y, best_D, rng, np.arange(n), np.array([], np.int64), epochs_full)

    # Build lookup tables
    linear_tbl = np.zeros((d, 256), np.float32)
    inter_tbl = np.zeros((d, 256, best_D), np.float32)
    inter_sq_tbl = np.zeros((d, 256), np.float32)
    for j in range(d):
        E = enc[j]
        start, end = ranges[j]
        w_col = w[start:end]
        V_col = V[start:end]  # (f_j, D)
        for v in range(256):
            x = E[v]  # (f_j,)
            linear_tbl[j, v] = np.dot(w_col, x)
            inter = V_col.T @ x  # (D,)
            inter_tbl[j, v] = inter
            inter_sq_tbl[j, v] = np.dot((V_col * x[:, None])**2, np.ones(D))  # sum over features

    # Write weights.bin
    magic = 0x464D31  # 'FM1'
    header = struct.pack("<3i", magic, d, best_D)
    body = struct.pack("<f", w0)
    body += linear_tbl.astype("<f4").tobytes()
    body += inter_tbl.astype("<f4").tobytes()
    body += inter_sq_tbl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: one byte class index (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2];
    if (d != 14 || D < 1 || D > 32) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 3);
    float w0 = *ptr++;
    size_t expected = 1 + (size_t)d * 256 * (1 + D + 1);
    if (nw != 12 + (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float (*lin)[256] = (const float (*)[256])ptr; ptr += d * 256;
    const float (*inter)[256] = (const float (*)[256])ptr; ptr += d * 256 * D;
    const float (*inter_sq)[256] = (const float (*)[256])ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float S[32];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        for (int u = 0; u < D; u++) S[u] = 0.0f;
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += lin[j][v];
            const float *iv = &inter[j][v * D];
            for (int u = 0; u < D; u++) S[u] += iv[u];
            sum_sq += inter_sq[j][v];
        }
        float dot = 0.0f;
        for (int u = 0; u < D; u++) dot += S[u] * S[u];
        float inter = 0.5f * (dot - sum_sq);
        float logit = linear + inter;
        unsigned char out = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```