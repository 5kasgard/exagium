```hypothesis
Family: label-fm (Factorization Machine, degree-2). Why: Adult has 14 mixed ordinal/categorical features where pairwise interactions (education×occupation, marital×sex, hours×capital) are known to matter; FM captures all pairwise interactions with O(k·d) parameters and inference using the (∑v)²−∑v² trick (k=4 embeddings per feature value). Expected: dev accuracy ≥ 0.858 (> label-linear 0.8524) at ≤ 1000 Ir/item (< label-mlp16 2325). Failure if accuracy ≤ 0.8524 or Ir/item > 1000.
```
```python
"""Factorization Machine (degree-2) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes like label-linear: ordinal z-scored, categorical one-hot over training values.
FM: w0 + sum(w_i x_i) + sum_{i<j} <v_i, v_j> x_i x_j  with k=4.
Exported as per-byte lookup tables: int32 magic 0x464D3131, d, k, C; float32 w0, W_lin[d][256], V[d][256][k].
Inference computes linear + FM term in O(d·k)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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

    # Build encoders per feature (same as label-linear)
    enc = []
    feat_sizes = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # We'll treat ordinal as continuous z-scored, but for FM we need embeddings per value
            # Use linear scaling into [-1,1] range for each quantile bin
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
            enc.append(E)
            feat_sizes.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            feat_sizes.append(len(vals))

    # Expand to design matrix Z (n x total_feat_dim)
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n, m = Z.shape  # m = total expanded features

    # FM parameters
    w0 = np.array([0.0], np.float32)
    w_lin = np.zeros(m, np.float32)
    V = (rng.normal(0, 0.01, (m, K)) * math.sqrt(2.0 / m)).astype(np.float32)

    # Adam state
    params = [w0, w_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, m)
            yy = y[idx]         # (B,)

            # Forward: linear + FM
            # linear part
            lin = z @ w_lin + w0[0]                    # (B,)
            # FM part: 0.5 * [ (sum_i v_i z_i)^2 - sum_i (v_i z_i)^2 ]
            # z is binary for categorical, continuous for ordinal
            vz = z[:, :, None] * V[None, :, :]         # (B, m, K)
            sum_vz = vz.sum(axis=1)                    # (B, K)
            sum_vz2 = (vz * vz).sum(axis=1)            # (B, K)
            fm = 0.5 * ((sum_vz * sum_vz).sum(axis=1) - sum_vz2.sum(axis=1))  # (B,)
            logits = lin + fm                          # (B,)

            # Binary cross-entropy gradient (C=2, treat as logistic)
            p = sigmoid(logits)
            grad_logits = (p - yy) / len(yy)           # (B,)

            # Gradients
            gw0 = grad_logits.sum()
            gw_lin = z.T @ grad_logits + L2 * w_lin

            # FM gradient w.r.t V: for each sample, grad = grad_logits * (sum_vz - vz)
            # Vectorized: (B, K) * (B, m, K) -> sum over B
            gV = (grad_logits[:, None, None] * (sum_vz[:, None, :] - vz)).sum(axis=0) + L2 * V

            grads = [np.array([gw0], np.float32), gw_lin.astype(np.float32), gV.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Now we need to fold the expanded features back into per-byte lookup tables
    # For each original feature j (0..d-1), each byte value 0..255:
    # - linear weight: sum of w_lin over the expanded dims for that value
    # - embedding V: sum of V over the expanded dims for that value (for categorical, it's the one-hot column; for ordinal, it's the scaled value)
    W_lin_table = np.zeros((d, 256), np.float32)
    V_table = np.zeros((d, 256, K), np.float32)

    off = 0
    for j in range(d):
        E = enc[j]  # (256, feat_size_j)
        fs = feat_sizes[j]
        # Linear weights per byte value
        W_lin_table[j] = (E @ w_lin[off:off+fs]).astype(np.float32)
        # Embeddings per byte value
        V_table[j] = (E @ V[off:off+fs]).astype(np.float32)
        off += fs

    # Pack weights: magic, d, K, C, w0, W_lin[d][256], V[d][256][K]
    out = struct.pack("<4i", 0x464D3131, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W_lin_table.astype("<f4").tobytes()
    out += V_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree-2) inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: int32 magic=0x464D3131, d, K, C; float32 w0, W_lin[d][256], V[d][256][K].
 * Computes w0 + sum_j W_lin[j][x_j] + 0.5 * ( ||sum_j V[j][x_j]||^2 - sum_j ||V[j][x_j]||^2 ). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 16 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *v_ptr = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int u = 0; u < K; u++) sum_v[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += W_lin[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) sum_v[u] += vj[u];
        }

        float sum_v2 = 0.0f, sum_sq = 0.0f;
        for (int u = 0; u < K; u++) {
            float s = sum_v[u];
            sum_v2 += s * s;
            // sum of squares of V[j][x_j][u] per feature
            float sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = V[((long)j * 256 + xi[j]) * K + u];
                sq += val * val;
            }
            sum_sq += sq;
        }
        float fm = 0.5f * (sum_v2 - sum_sq);
        float logit = lin + fm;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char best = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```