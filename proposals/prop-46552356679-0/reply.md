```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions captures feature combinations (e.g., education×occupation) that are predictive for Adult income. With factorization dimension D=8, it adds ~32K parameters (vs ~3.5K for linear) but inference stays O(d·D) per item. Tuning D∈{4,8,16} on the last 20% of train.in. If dev accuracy ≤0.8524 (label-linear), pairwise interactions don't help here.
```

```python
"""Factorization Machine for tabular label tasks: pairwise interactions via low-rank factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports per-byte lookup tables."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 256, 600000, 50
D_CANDIDATES = [4, 8, 16]  # tuned on validation split (last 20% of train.in)

MAGIC = 0x464D3130  # 'FM10'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(X, types):
    """Return list of encoding matrices E_j (256 x k_j) and feature slices."""
    encodings = []
    slices = []
    off = 0
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            v = col.astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]  # 256 x 1
            encodings.append(E.astype(np.float32))
            slices.append(slice(off, off + 1))
            off += 1
        else:
            vals = np.unique(col)
            K = len(vals)
            E = np.zeros((256, K), dtype=np.float32)
            E[vals, np.arange(K)] = 1.0
            encodings.append(E)
            slices.append(slice(off, off + K))
            off += K
    return encodings, slices, off

def fm_interaction(Z, V):
    """Z: (n, k), V: (k, D) -> interaction per sample (n,)"""
    ZV = Z @ V                    # (n, D)
    Z2V2 = (Z * Z) @ (V * V)      # (n, D)
    return 0.5 * np.sum(ZV * ZV - Z2V2, axis=1)

def train_fm(Z, y, D, rng, n_epochs, batch_size):
    n, k = Z.shape
    # init
    w = np.zeros(k, np.float32)
    V = (rng.uniform(-1, 1, (k, D)) * math.sqrt(6.0 / k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    mw, mV, mb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    vw, vV, vb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    t = 0
    Z2 = Z * Z
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            z, z2, yy = Z[idx], Z2[idx], y[idx]
            # forward
            lin = z @ w
            inter = fm_interaction(z, V)
            pred = bias + lin + inter
            # logistic loss gradient: dL/dpred = -y * sigmoid(-y*pred)
            # y in {-1, 1}
            g = -yy / (1.0 + np.exp(yy * pred))  # (batch,)
            # gradients
            g_col = g[:, None]
            grad_bias = g.mean()
            grad_w = (g_col * z).mean(axis=0) + L2 * w
            # d(inter)/dV = z.T @ (g * ZV) - V * (z2.T @ g)[:,None]
            ZV = z @ V
            grad_V = (z.T @ (g_col * ZV)) - V * (z2.T @ g)[:, None] + L2 * V
            # Adam update
            t += 1
            b1, b2 = 0.9, 0.999
            mw = b1 * mw + (1 - b1) * grad_w
            vw = b2 * vw + (1 - b2) * grad_w * grad_w
            mV = b1 * mV + (1 - b1) * grad_V
            vV = b2 * vV + (1 - b2) * grad_V * grad_V
            mb = b1 * mb + (1 - b1) * grad_bias
            vb = b2 * vb + (1 - b2) * grad_bias * grad_bias
            w -= LR * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + 1e-8)
            V -= LR * (mV / (1 - b1 ** t)) / (np.sqrt(vV / (1 - b2 ** t)) + 1e-8)
            bias -= LR * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
    return w, V, bias

def evaluate(Z, y, w, V, bias):
    pred = bias + Z @ w + fm_interaction(Z, V)
    y_pred = (pred > 0).astype(np.int64)
    return np.mean(y_pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    y = 2 * y_raw - 1  # {-1, 1}

    # split: last 20% for validation (tuning)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # build encodings on full training data (as per card: choose settings on tuning split, then train on all)
    encodings, slices, k = build_encodings(X_tr, types)
    # apply to train and val
    def encode(X_part):
        parts = [encodings[j][X_part[:, j]] for j in range(d)]
        return np.concatenate(parts, axis=1)
    Z_tr = encode(X_tr).astype(np.float32)
    Z_val = encode(X_val).astype(np.float32)

    # tune D on validation split
    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_tr)))
    best_D, best_acc = D_CANDIDATES[0], -1.0
    for D in D_CANDIDATES:
        w, V, bias = train_fm(Z_tr, y_tr, D, rng, n_epochs, BATCH)
        acc = evaluate(Z_val, (y_val + 1) // 2, w, V, bias)  # y_val in {-1,1} -> {0,1}
        if acc > best_acc:
            best_acc, best_D = acc, D

    # retrain on full training data with best_D
    print(f"best D={best_D}, val_acc={best_acc:.4f}", file=sys.stderr)
    encodings_full, slices_full, k_full = build_encodings(X, types)
    def encode_full(X_part):
        parts = [encodings_full[j][X_part[:, j]] for j in range(d)]
        return np.concatenate(parts, axis=1)
    Z_full = encode_full(X).astype(np.float32)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_full)))
    w, V, bias = train_fm(Z_full, y, best_D, rng, n_epochs_full, BATCH)

    # build per-byte lookup tables
    # linear_weights: d x 256 x C (C=2), but class 0 is zeros
    # factor_weights: d x 256 x D
    lin_table = np.zeros((d, 256, C), dtype=np.float32)
    fac_table = np.zeros((d, 256, best_D), dtype=np.float32)
    for j in range(d):
        sl = slices_full[j]
        w_j = w[sl]          # (k_j,)
        V_j = V[sl]          # (k_j, D)
        E_j = encodings_full[j]  # (256, k_j)
        lin_table[j, :, 1] = E_j @ w_j
        fac_table[j] = E_j @ V_j

    bias_arr = np.array([0.0, bias], dtype=np.float32)

    # pack weights: magic, d, D, C, linear_weights, bias, factor_weights
    out = struct.pack("<4i", MAGIC, d, best_D, C)
    out += lin_table.astype("<f4").tobytes()
    out += bias_arr.astype("<f4").tobytes()
    out += fac_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Weights: magic 0x464D3130, d, D, C; float linear[d*256*C], bias[C], factor[d*256*D].
 * Output: one byte per record (class index 0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C != 2 || D < 1 || D > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * D);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *bias = lin + (long)d * 256 * C;
    const float *fac = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_fac[64], sum_fac_sq[64];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = bias[0];
        scores[1] = bias[1];
        for (int f = 0; f < D; f++) { sum_fac[f] = 0.0f; sum_fac_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = lin + ((long)j * 256 + v) * C;
            scores[0] += lin_j[0];
            scores[1] += lin_j[1];
            const float *fac_j = fac + ((long)j * 256 + v) * D;
            for (int f = 0; f < D; f++) {
                float val = fac_j[f];
                sum_fac[f] += val;
                sum_fac_sq[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < D; f++) inter += 0.5f * (sum_fac[f] * sum_fac[f] - sum_fac_sq[f]);
        scores[1] += inter;  // FM output added to class 1 logit (class 0 fixed at 0)
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```