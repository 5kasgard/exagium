```hypothesis
Factorization Machine (label-fm): learns a linear term per byte value plus a low-rank
pairwise interaction term (embedding dim k=8). Adult has strong feature interactions
(education×occupation, marital×relationship) that linear models miss; FM captures them
in O(d·k) inference time. If dev accuracy ≤ 0.8524 (label-linear), interactions
aren't helping or rank 8 is insufficient.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via
low-rank embeddings. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports lookup tables:
int32 magic 0x464D0001, d, k, C; float32 T_lin[d][256], T_emb[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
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

    # FM parameters: linear weights per (feature, value), embeddings per (feature, value, k)
    W_lin = (rng.uniform(-1, 1, (d, 256)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_emb = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    n = X.shape[0]
    # Pre-gather indices for fast batch access
    X_idx = X.astype(np.int32)  # (n, d)

    params = [W_lin, W_emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)  # (batch, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X_idx[idx]  # (b, d)
            yy = y[idx]
            b = len(yy)

            # Linear term: (b, C)
            lin = bias + np.sum(W_lin[np.arange(d)[None, :], xi], axis=1)  # (b,) -> broadcast to (b,C)
            lin = np.tile(lin[:, None], (1, C))

            # FM interaction term: 0.5 * sum_k [ (sum_i v_ik)^2 - sum_i v_ik^2 ]
            # v shape: (b, d, K)
            v = W_emb[np.arange(d)[None, :], xi]  # (b, d, K)
            sum_v = v.sum(axis=1)                 # (b, K)
            sum_v2 = (v * v).sum(axis=1)          # (b, K)
            inter = 0.5 * ((sum_v * sum_v) - sum_v2).sum(axis=1, keepdims=True)  # (b, 1)
            inter = np.tile(inter, (1, C))

            logits = lin + inter
            g = sigmoid_grad(logits, yy)  # (b, C)

            # Gradients
            # dL/dbias = sum_b g_b
            g_bias = g.sum(axis=0)

            # dL/dW_lin[j, val] = sum_{b: xi[b,j]=val} g_b
            g_lin = np.zeros_like(W_lin)
            for j in range(d):
                vals = xi[:, j]
                for c in range(C):
                    np.add.at(g_lin[j, :, c], vals, g[:, c])

            # dL/dW_emb[j, val, k] = sum_{b: xi[b,j]=val} g_b * (sum_v[b,k] - v[b,j,k])
            # g shape (b,C), sum_v (b,K), v (b,d,K) -> need per-class gradients summed
            # Since we share embeddings across classes, gradient is sum_c g[:,c] * (sum_v - v[:,j,:])
            g_sum = g.sum(axis=1)  # (b,)
            g_emb = np.zeros_like(W_emb)
            for j in range(d):
                vals = xi[:, j]
                diff = sum_v - v[:, j, :]  # (b, K)
                # For each sample, add g_sum[b] * diff[b, k] to W_emb[j, vals[b], k]
                for b_idx in range(b):
                    val = vals[b_idx]
                    g_emb[j, val] += g_sum[b_idx] * diff[b_idx]

            # L2 regularization
            g_lin += L2 * W_lin
            g_emb += L2 * W_emb
            g_bias += L2 * bias

            grads = [g_lin, g_emb, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += W_emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 256 * sizeof(float)           /* W_lin */
        + (size_t)d * 256 * K * sizeof(float)       /* W_emb */
        + (size_t)C * sizeof(float);                /* bias */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *W_emb = W_lin + (size_t)d * 256;
    const float *bias  = W_emb + (size_t)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear term */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            for (int c = 0; c < C; c++) scores[c] += W_lin[(size_t)j * 256 + val];
        }

        /* FM interaction: 0.5 * sum_k [ (sum_i v_ik)^2 - sum_i v_ik^2 ] */
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v2, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            const float *v = W_emb + ((size_t)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vk = v[kk];
                sum_v[kk] += vk;
                sum_v2[kk] += vk * vk;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_v[kk];
            inter += 0.5f * (sv * sv - sum_v2[kk]);
        }
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```