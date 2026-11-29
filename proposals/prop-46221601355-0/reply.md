```hypothesis
Factorization machines (FM) model pairwise feature interactions via low-rank latent vectors, which are known to work well on tabular data with mixed categorical/ordinal features. Here we use the same per-byte encoding as label-linear (z-scored ordinal, one-hot categorical) and add a rank-4 FM layer on top of the linear term. Trained with Adam (lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))) it should exceed label-linear's 0.8524 dev accuracy while keeping inference cost low (O(d*k) per item). If dev accuracy ≤ 0.855 the extra complexity is not justified.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encoding: ordinal -> z-scored scalar, categorical -> one-hot over training values.
Model: w0 + w^T z + 0.5*(||V^T z||^2 - sum_i ||V_i||^2 z_i^2) per class.
Exported as per-byte lookup tables: magic 0x464D3130, d, D, k, C; float32 w0[C], linear[d][256][C], vtable[d][256][k][C]."""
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per column (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                               # (256, n_cat)
    D = sum(e.shape[1] for e in enc)                                   # total feature dim

    # Initialize parameters
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (D, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (D, K, C))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute V norm squared per feature per class for interaction gradient
    # We'll compute per batch
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = np.concatenate([e[X[idx, j]] for j, e in enumerate(enc)], axis=1).astype(np.float32)  # (B, D)
            yy = y[idx]

            # Forward
            linear = z @ w + w0                                        # (B, C)
            S = z @ V                                                   # (B, K, C)
            V_norm_sq = np.sum(V**2, axis=1)                            # (D, C)
            sq_sum = (z**2) @ V_norm_sq                                 # (B, C)
            interaction = 0.5 * (np.sum(S**2, axis=1) - sq_sum)         # (B, C)
            scores = linear + interaction                               # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)          # (B, C)

            # Gradients
            g_w0 = grad_scores.sum(axis=0)                              # (C,)
            g_w = z.T @ grad_scores + L2 * w                            # (D, C)

            # FM gradient: d/dV = z_i * S - z_i^2 * V_i   per feature i
            # We compute for each feature i: grad_V[i] = z[:,i][:,None,None] * S - (z[:,i]**2)[:,None,None] * V[i]
            # Vectorized:
            g_V = np.zeros_like(V)
            for i in range(D):
                zi = z[:, i]
                g_V[i] = (zi[:, None, None] * S - (zi**2)[:, None, None] * V[i]).sum(axis=0)
            g_V += L2 * V

            # Adam update
            t += 1
            for param, grad, m, v in [
                (w0, g_w0, m_w0, v_w0),
                (w, g_w, m_w, v_w),
                (V, g_V, m_V, v_V)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Build lookup tables
    linear_table = np.zeros((d, 256, C), np.float32)
    v_table = np.zeros((d, 256, K, C), np.float32)
    off = 0
    for j, e in enumerate(enc):
        feat_dim = e.shape[1]
        w_block = w[off:off+feat_dim]
        V_block = V[off:off+feat_dim]
        for b in range(256):
            f = e[b]                                                     # (feat_dim,)
            nz = np.where(f != 0)[0]
            for c in range(C):
                linear_table[j, b, c] = np.dot(f, w_block[:, c])
                if len(nz):
                    v_table[j, b, :, c] = np.sum(f[nz, None] * V_block[nz, :, c], axis=0)
        off += feat_dim

    # Write weights.bin
    magic = 0x464D3130  # 'FM10'
    hdr = struct.pack("<5i", magic, d, D, K, C)
    out = hdr
    out += w0.astype("<f4").tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += v_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax).
 * Weights format: int32 magic(0x464D3130), d, D, k, C;
 * float32 w0[C], linear[d][256][C], vtable[d][256][k][C] (row-major). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 20L + 4L*C + 4L*d*256*C + 4L*d*256*K*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *w0 = p; p += C;
    const float *linear = p; p += (long)d * 256 * C;
    const float *vtable = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *vsum = malloc(sizeof(float) * K);
    float *vcol = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int u = 0; u < K; u++) vsum[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += linear[((long)j * 256 + b) * C + c];
            }
            for (int u = 0; u < K; u++) {
                vcol[u] = vtable[(((long)j * 256 + b) * K + u) * C];  // first class? Wait, vtable is [d][256][K][C]
                // Actually we need vtable for each class. We'll accumulate per class inside c loop.
            }
            // Better: accumulate vsum per class.
        }
        // Re-accumulate per class because vtable is per class.
        for (int c = 0; c < C; c++) {
            float sq_sum = 0.0f;
            for (int u = 0; u < K; u++) vsum[u] = 0.0f;
            for (int j = 0; j < d; j++) {
                unsigned char b = xi[j];
                const float *vptr = vtable + (((long)j * 256 + b) * K + 0) * C + c;
                for (int u = 0; u < K; u++) {
                    float val = vptr[u * C];
                    vsum[u] += val;
                    sq_sum += val * val;
                }
            }
            float vsum_sq = 0.0f;
            for (int u = 0; u < K; u++) vsum_sq += vsum[u] * vsum[u];
            scores[c] += 0.5f * (vsum_sq - sq_sum);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```