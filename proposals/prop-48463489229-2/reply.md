```hypothesis
Factorization Machine (FM) captures pairwise feature interactions via low-rank factorization, which is crucial for tabular data like Adult where interactions (e.g., education×occupation, marital-status×relationship) drive income prediction. It adds only O(d·k) parameters over linear (k=8 latent dims), keeping inference fast. If dev accuracy ≤0.8524, interactions don't help or k is too small; if latency exceeds label-linear significantly, the factorized dot-product overhead dominates.
```
```python
"""Factorization Machine for tabular label tasks: binary FM with k latent factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes per card types (ordinal z-scored, categorical one-hot).
Tunes k on last 20% of train, then retrains on all. Exports per-feature lookup tables for fast inference.
Format: magic 0x464D31, int32 d, k, C=1; float32 w0, w_tab[d][256], V_tab[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 8, 16]  # tuned on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoder(X, types):
    """Return list of (256, dim_j) encoding matrices and flat_dim offsets."""
    enc, offsets = [], []
    off = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256,1)
            dim = 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            dim = len(vals)
        enc.append(E.astype(np.float32))
        offsets.append((off, off + dim))
        off += dim
    return enc, offsets, off


def encode_all(X, enc, offsets):
    n = X.shape[0]
    D = offsets[-1][1]
    Z = np.zeros((n, D), np.float32)
    for j, (off, end) in enumerate(offsets):
        Z[:, off:end] = enc[j][X[:, j]]
    return Z


def fm_logit(Z, w0, w, V):
    """Z: (n,D), w: (D,), V: (D,k) -> logits (n,)"""
    linear = Z @ w + w0
    ZV = Z @ V  # (n,k)
    Z2 = Z * Z
    V2 = V * V
    inter = 0.5 * np.sum(ZV * ZV - Z2 @ V2, axis=1)
    return linear + inter


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(Z, y, k, rng, n_epochs):
    n, D = Z.shape
    w0 = 0.0
    w = np.zeros(D, np.float32)
    V = (rng.normal(0, 0.01, (D, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = fm_logit(z, w0, w, V)
            p = sigmoid(logits)
            grad = (p - yy).astype(np.float32)  # (b,)
            # gradients
            g_w0 = grad.mean()
            g_w = (z.T @ grad) / len(yy) + L2 * w
            # V gradient: for each factor f, g_V[:,f] = (z * (grad[:,None] * (ZV[:,f] - z * V[:,f]))).mean(0) + L2*V[:,f]
            ZV = z @ V
            g_V = np.zeros_like(V)
            for f in range(k):
                tmp = grad * (ZV[:, f] - z @ V[:, f])
                g_V[:, f] = (z.T @ tmp) / len(yy) + L2 * V[:, f]
            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    return w0, w, V


def evaluate(Z, y, w0, w, V):
    logits = fm_logit(Z, w0, w, V)
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]

    # Build encoder on ALL training data (consistent with label-linear)
    enc, offsets, D = build_encoder(X, types)
    Z = encode_all(X, enc, offsets)

    # Validation split: last 20% in file order
    val_start = int(n * 0.8)
    tr_idx = np.arange(val_start)
    va_idx = np.arange(val_start, n)
    Z_tr, y_tr = Z[tr_idx], y[tr_idx]
    Z_va, y_va = Z[va_idx], y[va_idx]

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(tr_idx)))

    best_k, best_acc = K_CANDIDATES[0], -1.0
    for k in K_CANDIDATES:
        w0, w, V = train_fm(Z_tr, y_tr, k, np.random.default_rng(SEED), n_epochs)
        acc = evaluate(Z_va, y_va, w0, w, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best k
    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V = train_fm(Z, y, best_k, rng, n_epochs)

    # Convert flat w,V to per-feature lookup tables
    w_tab = np.zeros((len(offsets), 256), np.float32)
    V_tab = np.zeros((len(offsets), 256, best_k), np.float32)
    for j, (off, end) in enumerate(offsets):
        E = enc[j]  # (256, dim_j)
        w_tab[j] = E @ w[off:end]
        V_tab[j] = E @ V[off:end]

    # Write weights
    magic = 0x464D31  # "FM1"
    d = len(offsets)
    k = best_k
    C = 1
    header = struct.pack("<4i", magic, d, k, C)
    body = struct.pack("<f", w0) + w_tab.astype("<f4").tobytes() + V_tab.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Binary FM with k latent factors. Input: d bytes per record. Output: 1 byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 1 || d < 1 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w_tab = p + 1;
    const float *V_tab = p + 1 + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *V_sum = calloc(k, sizeof(float));
    float *V_sq_sum = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = w0;
        memset(V_sum, 0, k * sizeof(float));
        memset(V_sq_sum, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *w_row = w_tab + (long)j * 256 + v;
            logit += w_row[0];
            const float *V_row = V_tab + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float vf = V_row[f];
                V_sum[f] += vf;
                V_sq_sum[f] += vf * vf;
            }
        }
        for (int f = 0; f < k; f++) {
            logit += 0.5f * (V_sum[f] * V_sum[f] - V_sq_sum[f]);
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(V_sum); free(V_sq_sum);
    return 0;
}
```