```hypothesis
Factorization Machine (FM) with per-byte lookup tables captures pairwise feature interactions in O(d*k) time, critical for tabular data like Adult where combinations (education×occupation, marital-status×sex) are predictive. With embedding dim k=8, it adds ~800 params over linear but computes all interactions via (sum v_i)^2 - sum v_i^2. Expects to beat label-linear (0.8524) and approach label-mlp16 (0.8591) at similar Ir/item. Failure if dev accuracy ≤ 0.853 or Ir/item ≥ 3000.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes per-card types: ordinal z-scored, categorical one-hot.
Trains FM with Adam (lr=1e-2, L2=1e-4) on log loss. Chooses embedding dim k in {4,8,16} on last 20% tuning split.
Exports per-byte lookup tables: magic 0x464D0001, d, k, C; float32 lin[d][256], emb[d][256][k], bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoders(card, X):
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    return enc, dims


def expand(enc, dims, X):
    """Return list of (n, dim_j) expanded feature matrices per column."""
    Z = []
    for j, E in enumerate(enc):
        Z.append(E[X[:, j]])
    return Z


def fm_forward(Z, W, V, bias):
    """Z: list of (n, dim_j); W: (total_dim,); V: (total_dim, k); bias: scalar.
    Returns logits (n,)."""
    n = Z[0].shape[0]
    k = V.shape[1]
    linear = np.full(n, bias, np.float32)
    emb_sum = np.zeros((n, k), np.float32)
    off = 0
    for z in Z:
        d = z.shape[1]
        linear += z @ W[off:off + d]
        emb_sum += z @ V[off:off + d]
        off += d
    inter = 0.5 * ((emb_sum ** 2).sum(1) - (z @ (V ** 2)).sum(1).sum(1) if False else
                   (emb_sum ** 2).sum(1) - np.sum([(z @ (V[off:off + d] ** 2)).sum(1) for off, z in zip(np.cumsum([0] + [z.shape[1] for z in Z])[:-1], Z)], 0))
    # Correct inter: 0.5 * (sum(emb_sum^2) - sum_i (sum_f z_if v_f)^2) but vectorized:
    # Actually compute sum of squares of embeddings per example:
    sq_sum = np.zeros(n, np.float32)
    off = 0
    for z in Z:
        d = z.shape[1]
        sq_sum += (z @ (V[off:off + d] ** 2)).sum(1)
        off += d
    inter = 0.5 * ((emb_sum ** 2).sum(1) - sq_sum)
    return linear + inter


def train_fm(Z, y, k, rng, n_epochs):
    total_dim = sum(z.shape[1] for z in Z)
    C = 2
    W = (rng.uniform(-1, 1, total_dim) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    V = (rng.uniform(-1, 1, (total_dim, k)) * math.sqrt(6.0 / (total_dim * k))).astype(np.float32)
    bias = np.float32(0.0)
    params = [W, V, bias[None]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Z[0].shape[0]
    t = 0

    def sg(logits, yy):
        # logits (n,), binary labels yy (n,)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = p - yy
        return grad.astype(np.float32)

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch = [z[idx] for z in Z]
            yy = y[idx].astype(np.float32)
            logits = fm_forward(z_batch, W, V, bias)
            g = sg(logits, yy)  # (b,)

            # gradients
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)
            db = g.sum()

            off = 0
            for z in z_batch:
                d = z.shape[1]
                dW[off:off + d] += z.T @ g + L2 * W[off:off + d]
                # dV: for each dim, z.T @ (g * emb_sum_dim) - z.T @ (g * z @ V_dim) ??? 
                # FM gradient: d/dV_f = x_f * (g * emb_sum) - x_f^2 * (g * V_f)
                # But we have batch: for each example i, grad_V_f = x_if * g_i * (emb_sum_i - x_if * V_f)
                # Vectorized:
                emb_sum_batch = np.zeros((len(idx), k), np.float32)
                off2 = 0
                for z2 in z_batch:
                    d2 = z2.shape[1]
                    emb_sum_batch += z2 @ V[off2:off2 + d2]
                    off2 += d2
                for dim in range(k):
                    dV[off:off + d, dim] += z.T @ (g * emb_sum_batch[:, dim]) - (z * z).T @ (g * V[off:off + d, dim]) + L2 * V[off:off + d, dim]
                off += d

            grads = [dW, dV, np.array([db], np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            bias = params[2][0]
    return W, V, bias


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # split tuning (last 20%)
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    enc, dims = build_encoders(card, X_tr)
    Z_tr = expand(enc, dims, X_tr)
    Z_va = expand(enc, dims, X_va)

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 8, -1
    for k in K_CHOICES:
        W, V, bias = train_fm(Z_tr, y_tr, k, np.random.default_rng(SEED), min(MAX_EPOCHS, math.ceil(SAMPLES / split)))
        logits = fm_forward(Z_va, W, V, bias)
        preds = (logits > 0).astype(np.int64)
        acc = (preds == y_va).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on all data
    enc, dims = build_encoders(card, X)
    Z_all = expand(enc, dims, X)
    W, V, bias = train_fm(Z_all, y, best_k, np.random.default_rng(SEED), min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # build per-byte lookup tables
    lin_table = np.zeros((d, 256), np.float32)
    emb_table = np.zeros((d, 256, best_k), np.float32)
    off = 0
    for j in range(d):
        E = enc[j]
        dj = dims[j]
        lin_table[j] = E @ W[off:off + dj]
        emb_table[j] = E @ V[off:off + dj]
        off += dj

    # write weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, best_k, C)
    out += lin_table.astype("<f4").tobytes()
    out += emb_table.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). Binary FM with k-dim embeddings.
 * Weights: magic 0x464D0001, d, k, C; float32 lin[d][256], emb[d][256][k], bias. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * (1 + k) + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)d * 256;
    const float bias = emb[(long)d * 256 * k];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    float *emb_sq_sum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = bias;
        for (int dim = 0; dim < k; dim++) { emb_sum[dim] = 0.0f; emb_sq_sum[dim] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += lin[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int dim = 0; dim < k; dim++) {
                float ev = e[dim];
                emb_sum[dim] += ev;
                emb_sq_sum[dim] += ev * ev;
            }
        }

        float inter = 0.0f;
        for (int dim = 0; dim < k; dim++) {
            float s = emb_sum[dim];
            inter += s * s - emb_sq_sum[dim];
        }
        score += 0.5f * inter;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```