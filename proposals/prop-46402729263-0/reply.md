```hypothesis
Factorization Machine (FM) with 4 latent factors captures pairwise feature interactions crucial for Adult (e.g., education×occupation, marital-status×relationship) while retaining the per-byte lookup efficiency of label-linear. Shared embeddings + class-specific factor weights add only ~21K parameters. Expected dev accuracy >0.858 at ~1500 Ir/item (beating label-linear's 0.8524/719 and label-mlp16's 0.8591/2325). Failure: accuracy ≤0.853 or Ir/item ≥2500.
```
```python
"""Factorization Machine for tabular label tasks: per-byte linear + shared embeddings + factor weights.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: int32 magic 0x464D31, d, k, C; float32 L[d][256][C], E[d][256][k], U[k][C], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Build per-feature encodings (same as label-linear) for linear term initialization
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    Ktot = sum(dims)

    # Initialize params
    # Linear: per-byte lookup L[j][256][C] via joint linear model on encodings
    W_lin = (rng.uniform(-1, 1, (Ktot, C)) * math.sqrt(6.0 / Ktot)).astype(np.float32)
    b = np.zeros(C, np.float32)
    # Embeddings: per-byte per-factor E[j][256][k]
    E_emb = (rng.uniform(-0.01, 0.01, (d, 256, K))).astype(np.float32)
    # Factor weights: U[k][C]
    U = (rng.uniform(-0.01, 0.01, (K, C))).astype(np.float32)

    # Adam state
    params = [W_lin, b, E_emb, U]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute linear lookup tables L[j][256][C] = enc[j] @ W_lin[off:off+dim_j]
    # But we'll update W_lin and recompute L each epoch? No, better to train L directly as lookup.
    # Switch: train L directly as d*256*C table with L2. Simpler and matches infer.
    L = np.zeros((d, 256, C), np.float32)
    # Initialize L from joint linear model
    off = 0
    for j in range(d):
        L[j] = (enc[j] @ W_lin[off:off + dims[j]]).astype(np.float32)
        off += dims[j]
    params[0] = L  # replace W_lin with L

    # Re-init Adam state for L
    state[0] = (np.zeros_like(L), np.zeros_like(L))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y[idx]           # (B,)

            # Linear term: (B, C)
            lin = b + np.sum(L[np.arange(d), xb.T].transpose(1, 0, 2), axis=1)

            # FM term
            emb = E_emb[np.arange(d), xb.T]          # (d, B, K) -> transpose to (B, d, K)
            emb = emb.transpose(1, 0, 2)
            sum_v = emb.sum(axis=1)                  # (B, K)
            sum_sq_v = (emb * emb).sum(axis=1)       # (B, K)
            inter = ((sum_v * sum_v - sum_sq_v) @ U)  # (B, C)

            scores = lin + inter                     # (B, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_scores = (probs / len(yb)).astype(np.float32)  # (B, C)

            # Gradients
            # dL/dlinear = grad_scores
            # L[j][v][c] gets grad from samples where xb[:,j]==v
            gL = np.zeros_like(L)
            for j in range(d):
                # For each feature, scatter-add grad_scores[:,c] to gL[j, xb[:,j], c]
                np.add.at(gL[j], xb[:, j], grad_scores)
            gL += L2 * L

            gb = grad_scores.sum(axis=0) + L2 * b

            # Embedding gradients
            # inter = sum_f (sum_v[f]^2 - sum_sq_v[f]) * U[f, c]
            # d inter / d sum_v[f] = 2 * sum_v[f] * U[f, c]
            # d inter / d sum_sq_v[f] = -U[f, c]
            # d sum_v[f] / d emb[b, j, f] = 1
            # d sum_sq_v[f] / d emb[b, j, f] = 2 * emb[b, j, f]
            # So d inter / d emb[b, j, f] = sum_c grad_scores[b, c] * (2 * sum_v[b, f] * U[f, c] - U[f, c] * 2 * emb[b, j, f])
            # = 2 * sum_v[b, f] * (grad_scores[b] @ U[f]) - 2 * emb[b, j, f] * (grad_scores[b] @ U[f])
            # = 2 * (grad_scores[b] @ U[f]) * (sum_v[b, f] - emb[b, j, f])
            gU = np.zeros_like(U)
            gE = np.zeros_like(E_emb)

            # grad_scores @ U^T -> (B, K)
            gsv = grad_scores @ U.T                  # (B, K)
            # For each sample b, feature j, factor f:
            # gE[b, j, f] = 2 * gsv[b, f] * (sum_v[b, f] - emb[b, j, f])
            # Vectorized:
            # gsv_expanded: (B, 1, K)  ; sum_v_expanded: (B, 1, K) ; emb: (B, d, K)
            diff = sum_v[:, None, :] - emb           # (B, d, K)
            gE_batch = 2.0 * gsv[:, None, :] * diff  # (B, d, K)
            # Accumulate over batch
            for j in range(d):
                np.add.at(gE[j], xb[:, j], gE_batch[:, j, :])
            gE += L2 * E_emb

            # gU[f, c] = sum_b grad_scores[b, c] * (sum_v[b, f]^2 - sum_sq_v[b, f])
            gU = ((sum_v * sum_v - sum_sq_v).T @ grad_scores) + L2 * U  # (K, C)

            grads = [gL, gb, gE, gU]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x464D31  # 'FM1'
    out = struct.pack("<4i", magic, d, K, C)
    out += L.astype("<f4").tobytes()
    out += E_emb.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax).
 * Weights format: int32 magic 0x464D31, d, k, C; float32 L[d][256][C], E[d][256][k], U[k][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K
        + 4L * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *E = L + (long)d * 256 * C;
    const float *U = E + (long)d * 256 * K;
    const float *b = U + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq_v = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear term */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *lj = L + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lj[c];
        }

        /* FM interaction term */
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_sq_v[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = ej[f];
                sum_v[f] += v;
                sum_sq_v[f] += v * v;
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                inter += (sum_v[f] * sum_v[f] - sum_sq_v[f]) * U[(long)f * C + c];
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```