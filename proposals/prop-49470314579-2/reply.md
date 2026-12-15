```hypothesis
Factorization Machine (FM) with small latent dimension (k=4) captures pairwise feature interactions
missing in logistic regression, while keeping inference O(d*k) via precomputed per-column lookup tables.
Adult has 14 mixed-type columns where interactions (e.g., education×occupation) are known to help.
If dev accuracy does not exceed label-linear (0.8524) or inference cost rises significantly, the approach fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot-product interactions.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic seed 1)
Exports: magic 0x464D0001, d, k, C, bias, linear_table[d][256], latent_table[d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n, d = X.shape
    rng = np.random.default_rng(SEED)

    # Build per-column encodings and feature mapping (same as label-linear)
    enc = []          # list of (type, mapping) where mapping is 256 x n_feat for this column
    feat_starts = []  # global feature index for each column's first feature
    n_feats = 0
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            z = (np.arange(256, dtype=np.float64) - mu) / sd
            enc.append(("ordinal", z[:, None]))          # 256 x 1
            feat_starts.append(n_feats)
            n_feats += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(("categorical", E))               # 256 x n_vals
            feat_starts.append(n_feats)
            n_feats += len(vals)

    # Model parameters
    bias = np.float32(0.0)
    W = np.zeros(n_feats, dtype=np.float32)               # linear weights
    V = (rng.uniform(-0.01, 0.01, (n_feats, K))).astype(np.float32)  # latent vectors

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # Precompute feature matrix Z (n x n_feats) for training speed
    Z = np.zeros((n, n_feats), dtype=np.float32)
    for j in range(d):
        typ, M = enc[j]
        start = feat_starts[j]
        if typ == "ordinal":
            Z[:, start] = M[X[:, j], 0].astype(np.float32)
        else:
            Z[:, start:start+M.shape[1]] = M[X[:, j]].astype(np.float32)

    # Training loop
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]                 # (B, n_feats)
            yy = y[idx]                # (B,)
            # Forward
            linear = z @ W + bias                      # (B,)
            sumV = z @ V                               # (B, K)
            sumV2 = (z * z) @ (V * V)                  # (B, K)
            inter = 0.5 * np.sum(sumV * sumV - sumV2, axis=1)  # (B,)
            logit = linear + inter
            # Sigmoid + BCE gradient
            p = 1.0 / (1.0 + np.exp(-logit))           # (B,)
            grad = (p - yy).astype(np.float32)         # (B,)
            # Gradients
            g_bias = grad.mean()
            gW = (z.T @ grad) / len(idx) + L2 * W
            gV = (z.T @ (grad[:, None] * (sumV - V))) / len(idx) + L2 * V
            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + 1e-8)
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            W -= LR * (mW / (1 - beta1**t)) / (np.sqrt(vW / (1 - beta2**t)) + 1e-8)
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            V -= LR * (mV / (1 - beta1**t)) / (np.sqrt(vV / (1 - beta2**t)) + 1e-8)

    # Build lookup tables for inference: per column, per byte value
    linear_table = np.zeros((d, 256), dtype=np.float32)
    latent_table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        typ, M = enc[j]
        start = feat_starts[j]
        if typ == "ordinal":
            w = W[start]
            v = V[start]
            for val in range(256):
                z = M[val, 0]
                linear_table[j, val] = w * z
                latent_table[j, val] = v * z
        else:
            for val in range(256):
                row = M[val]
                if row.any():
                    idx = np.where(row)[0][0]
                    linear_table[j, val] = W[start + idx]
                    latent_table[j, val] = V[start + idx]
                else:
                    linear_table[j, val] = 0.0
                    latent_table[j, val] = 0.0

    # Write weights.bin
    magic = 0x464D0001
    C = card["classes"]
    hdr = struct.pack("<4i f", magic, d, K, C, bias)
    out = hdr + linear_table.astype("<f4").tobytes() + latent_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record = d bytes (d=14). Output record = 1 byte (class 0/1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hdr[1], K = (int)hdr[2], C = (int)hdr[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    float *p = (float *)(hdr + 4);
    float bias = *p++;
    float *linear_table = p; p += (long)d * 256;
    float *latent_table = p; p += (long)d * 256 * K;
    long expected = 20 + 4L * ((long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sumV[4], sumV2[4];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = bias;
        for (int u = 0; u < K; u++) sumV[u] = sumV2[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += linear_table[(long)j * 256 + v];
            const float *lv = latent_table + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = lv[u];
                sumV[u] += val;
                sumV2[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sumV[u] * sumV[u] - sumV2[u];
        inter *= 0.5f;
        float logit = lin + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```