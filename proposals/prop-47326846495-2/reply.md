```hypothesis
Factorization Machines (FM) capture pairwise feature interactions crucial for Adult
(e.g., education×occupation, marital-status×sex) with O(d·k) inference cost.
Using the same per-byte encodings as label-linear but adding a latent dimension k=8
should beat 0.8524 accuracy while staying well below GBDT's 7570 Ir/item.
If dev accuracy ≤ 0.855 the interaction gain does not justify the extra parameters.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D3130, d, k, C; float32 T_lin[d][256][C], b_lin[C],
T_lat[d][256][C*k] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8                 # latent dimension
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

    # Build per-column encodings (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                               # 256 x n_cat

    # Expand to full design matrix Z (n x D)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, D = Z.shape

    # FM parameters: linear weights (D x C), latent vectors (D x C x K), biases (C)
    W_lin = (rng.normal(0, 0.01, (D, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (D, C, K))).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    # Column slices for fast indexing
    col_slices = []
    off = 0
    for E in enc:
        col_slices.append(slice(off, off + E.shape[1]))
        off += E.shape[1]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                      # (B, D)
            yy = y[idx]                     # (B,)

            # ----- Forward -----
            # Linear part: z @ W_lin + b  -> (B, C)
            lin = z @ W_lin + b

            # Interaction part: 0.5 * sum_k ( (sum_d z_d v_dck)^2 - sum_d z_d^2 v_dck^2 )
            # z is one-hot per column, but we can use the slice structure to compute efficiently.
            # For each column j, only one feature is non-zero per example.
            # We'll compute sum_v and sum_v_sq per class per latent dim.
            B = z.shape[0]
            sum_v = np.zeros((B, C, K), np.float32)
            sum_v_sq = np.zeros((B, C, K), np.float32)
            for sl in col_slices:
                # z[:, sl] is (B, D_j) with one 1 per row
                nz = np.where(z[:, sl])[1]          # feature index within slice for each example
                for c in range(C):
                    for k in range(K):
                        v_slice = V[sl, c, k]       # (D_j,)
                        v_vals = v_slice[nz]        # (B,)
                        sum_v[:, c, k] += v_vals
                        sum_v_sq[:, c, k] += v_vals * v_vals
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=2)   # (B, C)

            scores = lin + inter                       # (B, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)   # (B, C)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B                    # (B, C)

            # ----- Backward -----
            # Linear gradients
            grad_W_lin = z.T @ grad_scores + L2 * W_lin   # (D, C)
            grad_b = grad_scores.sum(axis=0)              # (C,)

            # Latent gradients
            grad_V = np.zeros_like(V)
            for sl in col_slices:
                nz = np.where(z[:, sl])[1]
                for c in range(C):
                    for k in range(K):
                        v_slice = V[sl, c, k]
                        v_vals = v_slice[nz]              # (B,)
                        # dL/dv = grad_scores[:, c] * (sum_v[:, c, k] - v_vals)
                        g = grad_scores[:, c] * (sum_v[:, c, k] - v_vals)
                        # accumulate to grad_V[sl, c, k] at positions nz
                        np.add.at(grad_V[sl, c, k], nz, g)
            grad_V += L2 * V

            # ----- Adam update -----
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, grad, m, v in [(W_lin, grad_W_lin, m_W, v_W),
                                      (V, grad_V, m_V, v_V),
                                      (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Export weights in per-byte lookup tables -----
    # We need T_lin[d][256][C] and T_lat[d][256][C*K]
    T_lin = np.zeros((d, 256, C), np.float32)
    T_lat = np.zeros((d, 256, C * K), np.float32)
    off = 0
    for j, E in enumerate(enc):
        D_j = E.shape[1]
        # For each possible byte value v (0..255), the expanded feature vector is E[v]
        # Linear: T_lin[j, v, c] = E[v] @ W_lin[off:off+D_j, c]
        T_lin[j] = (E.astype(np.float32) @ W_lin[off:off + D_j]).astype(np.float32)
        # Latent: for each class c and latent k, T_lat[j, v, c*K + k] = E[v] @ V[off:off+D_j, c, k]
        for c in range(C):
            for k in range(K):
                T_lat[j, :, c * K + k] = (E.astype(np.float32) @ V[off:off + D_j, c, k]).astype(np.float32)
        off += D_j

    # Pack weights
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += T_lat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from header). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected weight size: T_lin[d][256][C] + b_lin[C] + T_lat[d][256][C*K]
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *T_lat = b_lin + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate once
    float *sum_v = (float *)malloc(sizeof(float) * C * K);
    float *sum_v_sq = (float *)malloc(sizeof(float) * C * K);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with biases
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        // Initialize interaction accumulators
        memset(sum_v, 0, sizeof(float) * C * K);
        memset(sum_v_sq, 0, sizeof(float) * C * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            const float *lat_row = T_lat + ((long)j * 256 + v) * C * K;

            // Linear part
            for (int c = 0; c < C; c++) scores[c] += lin_row[c];

            // Latent part: accumulate per class per K
            for (int c = 0; c < C; c++) {
                const float *v_ptr = lat_row + c * K;
                float *sv = sum_v + c * K;
                float *sv2 = sum_v_sq + c * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = v_ptr[kk];
                    sv[kk] += val;
                    sv2[kk] += val * val;
                }
            }
        }

        // Add interaction term to scores
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            float *sv = sum_v + c * K;
            float *sv2 = sum_v_sq + c * K;
            for (int kk = 0; kk < K; kk++) {
                inter += 0.5f * (sv[kk] * sv[kk] - sv2[kk]);
            }
            scores[c] += inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_v); free(sum_v_sq); free(scores);
    return 0;
}
```