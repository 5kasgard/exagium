```hypothesis
Family: label-fm (Factorization Machine, 2nd order, rank k=4).
Why: Adult has 14 mixed-type features where pairwise interactions (e.g., education × occupation, capital-gain × hours) are known to help. A rank-4 FM adds only ~56 interaction parameters to the linear baseline, keeping inference ~O(d·k) ≈ 56 FLOPs/item. It should lift accuracy above label-linear (0.8524) while staying near its 719 Ir/item cost.
Failure signal: dev accuracy ≤ 0.8524 or Ir/item > 1500.
```

```python
"""Factorization Machine (2nd order, rank k) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored (1 dim), categorical -> one-hot over training values.
Model: y = w0 + sum_i w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j
       = w0 + w·x + 0.5 * [ (sum_i v_i x_i)^2 - sum_i (v_i x_i)^2 ]
Exported weights (little-endian):
  magic 0x464D3231 ('FM21'), d, k, C(=2), W=1+d+k*d
  float32 T[d][256][W]  # per-byte lookup: [w_i, v_i1..v_ik] for that feature value
  float32 b1[W]         # bias terms: [w0, 0..0] (only first used)
Inference computes linear + FM part in one pass."""
import json, math, struct, sys

import numpy as np

K = 4                 # FM rank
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

    # Build per-feature encodings: ordinal -> 1 dim (z-scored), categorical -> one-hot
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                               # (256, n_cat)

    # Flatten to design matrix Z: each feature value -> its encoding vector
    # Z shape: (n, sum_j dim_j)
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n, k = Z.shape

    # FM parameters: w0 (scalar), w (k), V (k, K)
    # We'll optimize concatenated [w0, w, V.ravel()] but w0 only applies to constant 1
    # For SGD convenience, add a constant column of 1s to Z for w0
    Z_bias = np.concatenate([np.ones((n, 1), np.float32), Z], axis=1)   # (n, 1+k)
    k_bias = 1 + k
    W_fm = (rng.uniform(-1, 1, (k_bias, K)) * math.sqrt(6.0 / k_bias)).astype(np.float32)  # V including bias row (unused for FM)
    w_lin = np.zeros(k_bias, np.float32)                                 # w0, w1..wk
    # Initialize w_lin[0] to log-odds of positive class for faster convergence
    pos = (y == 1).mean()
    if 0 < pos < 1:
        w_lin[0] = math.log(pos / (1 - pos))

    params = [w_lin, W_fm]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        # For binary C=2, we compute gradient of cross-entropy w.r.t logits
        # Using softmax for generality
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]              # (b, k)
            zb = Z_bias[idx]        # (b, 1+k)
            yy = y[idx]

            # Linear part: zb @ w_lin  -> (b,)
            lin = zb @ w_lin

            # FM part: 0.5 * [ (sum_i v_i z_i)^2 - sum_i (v_i z_i)^2 ]
            # V is (1+k, K), but bias row (index 0) not used for interactions
            # Compute zV = z @ V[1:]  -> (b, K)
            zV = z @ W_fm[1:]       # (b, K)
            fm = 0.5 * ((zV * zV).sum(axis=1) - (z * z) @ (W_fm[1:] * W_fm[1:]).sum(axis=1))

            logits = np.stack([lin + fm, -lin - fm], axis=1)  # (b, 2) for binary
            g = sigmoid_grad(logits, yy)                      # (b, 2)

            # Gradient w.r.t logits for class 1 minus class 0
            # dL/dlogit_1 = g[:,1], dL/dlogit_0 = g[:,0]
            # For our parameterization logit_1 = lin+fm, logit_0 = -(lin+fm)
            # So dL/d(lin+fm) = g[:,1] - g[:,0]
            dL = (g[:, 1] - g[:, 0]).astype(np.float32)       # (b,)

            # Gradient for linear weights: zb.T @ dL + L2 * w_lin
            grad_w = zb.T @ dL + L2 * w_lin

            # Gradient for V: for each feature i (1..k), dL/dV_i = dL * z_i * (zV - z_i * V_i)
            # Vectorized: dL[:,None] * z[:,:,None] * (zV[:,None,:] - z[:,:,None] * W_fm[1:,None,:])
            # But simpler: outer product approach
            # dFM/dV_i = z_i * (zV - z_i * V_i)
            # So grad_V = sum_b dL_b * z_b[:,None] * (zV_b[None,:] - z_b[:,None] * W_fm[1:])
            # Let's compute efficiently:
            diff = zV[:, None, :] - z[:, :, None] * W_fm[1:, None, :]  # (b, k, K)
            grad_V = (dL[:, None, None] * z[:, :, None] * diff).sum(axis=0)  # (k, K)
            grad_V += L2 * W_fm[1:]

            # No gradient for V[0] (bias row)
            grad_V_full = np.vstack([np.zeros((1, K), np.float32), grad_V])

            grads = [grad_w, grad_V_full]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export per-byte lookup tables T[j][byte][W] where W = 1 + K
    # For each feature j, each byte value b, we need:
    #   T[j][b][0] = w_j * enc_j[b]        (linear weight contribution)
    #   T[j][b][1:1+K] = V_j * enc_j[b]    (FM vector contribution)
    # For bias (j = d), T[d][0][0] = w0, rest 0
    W = 1 + K
    T_list = []
    # Linear weights per feature: w_lin[1:] corresponds to Z columns
    # Need to map back to per-feature, per-byte
    lin_ptr = 1  # skip w0
    V_ptr = 1    # skip bias row in W_fm
    for j, E in enumerate(enc):
        dim = E.shape[1]
        w_seg = w_lin[lin_ptr:lin_ptr + dim]          # (dim,)
        V_seg = W_fm[V_ptr:V_ptr + dim]               # (dim, K)
        # For each byte value, contribution = E[byte] @ w_seg (scalar) and E[byte] @ V_seg (K,)
        T_j = np.zeros((256, W), np.float32)
        T_j[:, 0] = E @ w_seg
        T_j[:, 1:] = E @ V_seg
        T_list.append(T_j)
        lin_ptr += dim
        V_ptr += dim

    # Bias table: only first byte (0) used, stores w0 in first column
    T_bias = np.zeros((256, W), np.float32)
    T_bias[0, 0] = w_lin[0]
    T_list.append(T_bias)

    # b1: only first element used (w0), but infer expects W floats
    b1 = np.zeros(W, np.float32)
    b1[0] = 0.0  # w0 already in T_bias; infer adds b1 after summing T

    # Pack: magic, d+1 (including bias as extra feature), K, C
    # But infer expects d = input bytes = 14. We'll store bias as a separate "feature" at index d
    # Actually, infer.c loops j=0..d-1 and adds T[j][xi[j]]. We'll add bias by having an extra constant feature.
    # Simpler: set d_out = d + 1, and in infer we'll feed a constant 0 byte for the bias feature.
    # But the input records are fixed at 14 bytes. So we must handle bias differently.
    # Option: store w0 in b1[0] and have infer add it once. Let's do that.
    # So d_out = d (14), W = 1+K, T has d tables, b1 has W (b1[0]=w0, rest 0)
    # infer: acc = b1; for j: acc += T[j][xi[j]]; then linear = acc[0], fm_vec = acc[1:]

    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += np.stack(T_list[:d]).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (2nd order, rank K) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic=0x464D3231, d, K, C
 *   float32 T[d][256][W]   where W = 1+K
 *   float32 b1[W]
 * Input record: d bytes. Output: 1 byte class (0 or 1).
 * Model: linear = w0 + sum_j w_j(x_j)
 *        fm_vec = sum_j v_j(x_j)           (K-dim)
 *        fm = 0.5 * (|fm_vec|^2 - sum_j |v_j(x_j)|^2)
 *        logit = linear + fm  (for class 1), -logit for class 0
 *        Predict argmax.
 */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    int W = 1 + K;
    if (C != 2 || K < 1 || d < 1 || d > 256 ||
        nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *v_sq = malloc(sizeof(float) * W);  // only [1..K] used for sum of squares
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int w = 1; w < W; w++) v_sq[w] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
            for (int w = 1; w < W; w++) v_sq[w] += t[w] * t[w];
        }
        float linear = acc[0];
        float fm_vec_sq = 0.0f, fm_sq_sum = 0.0f;
        for (int w = 1; w < W; w++) {
            float v = acc[w];
            fm_vec_sq += v * v;
            fm_sq_sum += v_sq[w];
        }
        float fm = 0.5f * (fm_vec_sq - fm_sq_sum);
        float logit = linear + fm;
        // Binary: class 1 if logit > 0 else 0
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```