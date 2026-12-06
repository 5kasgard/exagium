```hypothesis
Family: label-fm (Factorization Machine, degree-2, rank-4).
Why: Adult income has strong pairwise interactions (education×occupation, marital×relationship, hours×capital) that linear models miss. FM captures all pairwise interactions via low-rank factors (O(d·K) params vs O(d²)), adding only ~110 multiply-adds/item over linear. Rank K=4 keeps inference fast (target <1000 Ir/item) while modeling interactions.
Failure signal: Dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-mlp16 (2325), meaning the interaction modeling doesn't pay off.
```
```python
"""Factorization Machine (degree 2, rank K) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports per-byte lookup tables for linear + factor weights.
Format: int32 magic 0x464D4C31, d, K, C, D; float32 T[C][d][256], V[C][d][256][K], b[C]."""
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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoders and map from (col, value) -> expanded feature index and weight
    enc = []          # list of (256, feat_dim) matrices
    feat_of_col = []  # list of (256,) -> feature index for each value, -1 for unused
    val_weight = []   # list of (256,) -> weight (z-score for ordinal, 1.0 for categorical)
    col_feat_start = []
    D = 0
    for j, t in enumerate(types):
        col_feat_start.append(D)
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256, 1)
            enc.append(E)
            idx = np.full(256, D, dtype=np.int32)
            wgt = E[:, 0]
            feat_of_col.append(idx)
            val_weight.append(wgt)
            D += 1
        else:
            vals = np.unique(X[:, j])
            nvals = len(vals)
            E = np.zeros((256, nvals), dtype=np.float32)
            E[vals, np.arange(nvals)] = 1.0
            enc.append(E)
            idx = np.full(256, -1, dtype=np.int32)
            idx[vals] = D + np.arange(nvals)
            wgt = np.ones(256, dtype=np.float32)
            wgt[~np.isin(np.arange(256), vals)] = 0.0
            feat_of_col.append(idx)
            val_weight.append(wgt)
            D += nvals

    # Expanded feature matrix Z (n, D)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # FM parameters: w[C, D], v[C, D, K], b[C]
    scale = math.sqrt(6.0 / D)
    w = (rng.uniform(-1, 1, (C, D)) * scale).astype(np.float32)
    v = (rng.uniform(-1, 1, (C, D, K)) * math.sqrt(6.0 / (D * K))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mw, mv, mb = np.zeros_like(w), np.zeros_like(v), np.zeros_like(b)
    vw, vv, vb = np.zeros_like(w), np.zeros_like(v), np.zeros_like(b)
    t = 0

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)  # (batch, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, D)
            yy = y[idx]         # (B,)

            # Forward: logits = z @ w[c].T + 0.5 * sum_k ( (z @ v[c,:,k])^2 - z^2 @ v[c,:,k]^2 ) + b[c]
            # Compute for all classes
            lin = z @ w.T + b                     # (B, C)
            zv = z @ v.transpose(1, 0, 2)         # (B, C, K)  -- z[D] * v[C,D,K] -> sum_D
            z2 = z * z                            # (B, D)
            v2 = v * v                            # (C, D, K)
            z2v2 = z2 @ v2.transpose(1, 0, 2)     # (B, C, K)
            fm = 0.5 * ((zv * zv - z2v2).sum(axis=2))  # (B, C)
            logits = lin + fm

            g = softmax_grad(logits, yy)          # (B, C)

            # Gradients
            # dw[c] = z.T @ g[:,c] + L2 * w[c]
            # dv[c,:,k] = z.T @ (g[:,c] * (zv[:,c,k] - z * v[c,:,k])) + L2 * v[c,:,k]
            # db[c] = g[:,c].sum()
            grad_w = z.T @ g + L2 * w             # (D, C) -> transpose to (C, D)
            grad_w = grad_w.T
            grad_b = g.sum(axis=0)

            # dv: for each class c, factor k
            # g_bc = g[:,c]  (B,)
            # zv_bck = zv[:,c,k]  (B,)
            # v_ck = v[c,:,k]  (D,)
            # term = g_bc * (zv_bck[:,None] - z * v_ck[None,:])  (B, D)
            # dv_ck = z.T @ term + L2 * v_ck
            grad_v = np.zeros_like(v)
            for c in range(C):
                gc = g[:, c]                      # (B,)
                for k in range(K):
                    zv_ck = zv[:, c, k]           # (B,)
                    v_ck = v[c, :, k]             # (D,)
                    term = gc[:, None] * (zv_ck[:, None] - z * v_ck[None, :])  # (B, D)
                    grad_v[c, :, k] = z.T @ term + L2 * v_ck

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w
            mw = beta1 * mw + (1 - beta1) * grad_w
            vw = beta2 * vw + (1 - beta2) * (grad_w * grad_w)
            m_hat = mw / (1 - beta1 ** t)
            v_hat = vw / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # v
            mv = beta1 * mv + (1 - beta1) * grad_v
            vv = beta2 * vv + (1 - beta2) * (grad_v * grad_v)
            m_hat = mv / (1 - beta1 ** t)
            v_hat = vv / (1 - beta2 ** t)
            v -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # b
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * (grad_b * grad_b)
            m_hat = mb / (1 - beta1 ** t)
            v_hat = vb / (1 - beta2 ** t)
            b -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Build lookup tables T[C][d][256] and V[C][d][256][K]
    T = np.zeros((C, d, 256), dtype=np.float32)
    V = np.zeros((C, d, 256, K), dtype=np.float32)
    for j in range(d):
        fj = feat_of_col[j]      # (256,)
        wj = val_weight[j]       # (256,)
        for c in range(C):
            # Linear: T[c,j,v] = sum_f w[c,f] * phi_j(v)_f
            # phi is sparse: only fj[v] is non-zero with weight wj[v]
            valid = fj >= 0
            T[c, j, valid] = w[c, fj[valid]] * wj[valid]
            # Factor: V[c,j,v,k] = v[c, fj[v], k] * wj[v]
            for k in range(K):
                V[c, j, valid, k] = v[c, fj[valid], k] * wj[valid]

    # Pack weights
    # Header: magic, d, K, C, D
    header = struct.pack("<5i", 0x464D4C31, d, K, C, D)
    # T: (C, d, 256) -> flatten in order C, d, 256
    T_bytes = T.astype("<f4").tobytes()
    # V: (C, d, 256, K) -> flatten C, d, 256, K
    V_bytes = V.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + T_bytes + V_bytes + b_bytes)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2, rank K) for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: argmax class.
 * Weights format: int32 magic(0x464D4C31), d, K, C, D;
 *   float32 T[C][d][256], V[C][d][256][K], b[C] (all little-endian). */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], D = hd[4];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 20L + 4L * ((long)C * d * 256 + (long)C * d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *V = T + (long)C * d * 256;
    const float *b = V + (long)C * d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part + bias
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += T[((long)c * d + j) * 256 + v];
            }
        }

        // Factorization Machine part: 0.5 * sum_k (sum_j v_jk)^2 - sum_j v_jk^2
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                sum_v[c * K + kk] = 0.0f;
                sum_v2[c * K + kk] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                const float *Vcj = V + (((long)c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = Vcj[kk];
                    sum_v[c * K + kk] += val;
                    sum_v2[c * K + kk] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                scores[c] += 0.5f * (sv * sv - sum_v2[c * K + kk]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```