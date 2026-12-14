```hypothesis
Family: label-fm (Factorization Machine on byte fields).
Why: The Adult dataset has 14 fields with known ordinal/categorical types. A linear model (label-linear) ignores feature interactions; a full MLP (label-mlp16) adds a hidden layer but at 3× the inference cost. A field-aware FM adds pairwise interactions via low-rank embeddings (k=4) per field and per class, capturing non-linearities while keeping inference at ~1.5× label-linear cost (≈1100 Ir/item). The model stays deterministic, single-threaded, and uses the same per-byte lookup-table export as label-linear.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 2000, the family does not meet its goal.
```
```python
"""label-fm: Field-aware Factorization Machine for tabular byte fields.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, H, C, k; float32 T[d][256][C], b1[C], V[d][256][C][k].
H=0 (no hidden layer). k=4 latent factors. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Linear part uses the same ordinal z-score / categorical one-hot encoding as label-linear.
FM part learns an embedding per field, per byte value, per class, per factor directly (no encoding)."""
import json, math, struct, sys

import numpy as np

K = 4                 # latent factors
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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # --- Build linear encoding (same as label-linear) ---
    enc = []
    enc_dim = []
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)   # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        enc_dim.append(E.shape[1])
    total_dim = sum(enc_dim)

    # --- Parameters ---
    # Linear: W1[total_dim, C], b1[C]
    W1 = np.zeros((total_dim, C), np.float32)
    b1 = np.zeros(C, np.float32)
    # FM embeddings: V[d, 256, C, K]
    V = rng.uniform(-0.01, 0.01, (d, 256, C, K)).astype(np.float32)

    params = [W1, b1, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute encoded design matrix Z (n, total_dim)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                     # (B, total_dim)
            xb = X[idx]                    # (B, d) uint8
            yy = y[idx]                    # (B,)

            # Forward
            lin = z @ W1 + b1              # (B, C)
            fm = np.zeros((len(idx), C), np.float32)
            for c in range(C):
                for f in range(K):
                    v = V[:, xb.T, c, f]       # (d, B)
                    s_sum = v.sum(axis=0)       # (B,)
                    s_sq  = (v * v).sum(axis=0) # (B,)
                    fm[:, c] += 0.5 * (s_sum * s_sum - s_sq)

            scores = lin + fm
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)   # (B, C)

            # Gradients
            grad_W1 = z.T @ grad_scores + L2 * W1                # (total_dim, C)
            grad_b1 = grad_scores.sum(axis=0)                    # (C,)

            grad_V = np.zeros_like(V)
            for c in range(C):
                for f in range(K):
                    v = V[:, xb.T, c, f]               # (d, B)
                    s_sum = v.sum(axis=0)               # (B,)
                    # dL/dv_{j,b} = grad_scores[b,c] * (s_sum[b] - v_{j,b})
                    g = grad_scores[:, c]               # (B,)
                    for j in range(d):
                        grad_V[j, xb[:, j], c, f] += g * (s_sum - v[j])

            grad_V += L2 * V

            grads = [grad_W1, grad_b1, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # --- Export per-byte linear lookup tables T[d][256][C] ---
    T = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, E in enumerate(enc):
        T[j] = E @ W1[off:off + E.shape[1]]
        off += E.shape[1]

    # Pack weights.bin
    # Header: magic, d, H, C, k
    H = 0
    hdr = struct.pack("<5i", 0x464D4C31, d, H, C, K)
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class index 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x464D4C31, d, H, C, k
 *   float32 T[d][256][C]          // linear per-byte contributions
 *   float32 b1[C]                 // linear bias
 *   float32 V[d][256][C][k]       // FM embeddings
 * H must be 0. */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (H != 0 || C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights config\n"); return 3; }

    size_t expected = 20
        + 4L * d * 256 * C          // T
        + 4L * C                    // b1
        + 4L * d * 256 * C * K;     // V
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * C;
    const float *V = b1 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += tj[c];
        }

        // FM part
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float s_sum = 0.0f, s_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = V[(((long)j * 256 + xi[j]) * C + c) * K + f];
                    s_sum += v;
                    s_sq  += v * v;
                }
                scores[c] += 0.5f * (s_sum * s_sum - s_sq);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```