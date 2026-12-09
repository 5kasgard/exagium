```hypothesis
Family: label-fm (Factorization Machine with k=8 latent factors per class).
Why: Adult income prediction benefits from feature interactions (e.g., education × occupation, marital-status × hours-per-week). A factorization machine models all pairwise interactions via low-rank dot products, adding only O(d*k) inference cost over linear (d=14, k=8, C=2 → ~224 extra FLOPs/item). This should surpass label-linear (0.8524) and approach label-mlp16 (0.8591) at lower instruction count.
Failure signal: If dev accuracy ≤ 0.8524, pairwise interactions are not predictive enough or k=8 is too small for this task.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D4C31, d, k, C; float32 bias[C], linear[d*256*C], emb[d*256*C*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 200000, 50
MAGIC = 0x464D4C31  # 'FML1'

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
    # Parameters
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, C, K)) * 0.01).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward: compute scores for each class
            # bias: (C,)
            # linear: sum_j linear[j, xb[:,j], :] -> (b, C)
            # interaction: for each class c, 0.5 * sum_f (sum_j emb[j, xb[:,j], c, f])^2 - sum_j emb^2
            scores = bias[None, :] + np.sum(linear[np.arange(d)[None, :], xb[:, :, None], :], axis=1)  # (b, C)

            # Interaction term
            # emb shape (d, 256, C, K) -> gather to (b, d, C, K)
            emb_gather = emb[np.arange(d)[None, :], xb[:, :, None], :, :]  # (b, d, C, K)
            sum_emb = np.sum(emb_gather, axis=1)          # (b, C, K)
            sq_sum_emb = np.sum(emb_gather ** 2, axis=1)  # (b, C, K)
            inter = 0.5 * np.sum(sum_emb ** 2 - sq_sum_emb, axis=2)  # (b, C)
            scores += inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (b, C)
            probs[np.arange(b), yb] -= 1.0
            grad_scores = probs / b  # (b, C)

            # Gradients
            g_bias = np.sum(grad_scores, axis=0)  # (C,)
            # linear grad: for each j, scatter-add grad_scores[:,c] to linear[j, xb[:,j], c]
            g_linear = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(g_linear[j, :, c], vals, grad_scores[:, c])
            # emb grad: demb[j, v, c, f] = sum_{i: xb[i,j]=v} grad_scores[i,c] * (sum_emb[i,c,f] - emb[j,v,c,f])
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    g_sc = grad_scores[:, c]  # (b,)
                    sum_emb_c = sum_emb[:, c, :]  # (b, K)
                    emb_j = emb[j, vals, c, :]    # (b, K)
                    diff = sum_emb_c - emb_j      # (b, K)
                    # outer product: (b,) * (b, K) -> (b, K), then scatter-add over vals
                    for f in range(K):
                        np.add.at(g_emb[j, :, c, f], vals, g_sc * diff[:, f])

            # L2 regularization
            g_linear += L2 * linear
            g_emb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_linear
            v_lin = beta2 * v_lin + (1 - beta2) * (g_linear * g_linear)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad params\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sq_sum_emb = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_ptr[c];
        }

        // Interaction term
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                sum_emb[c * K + f] = 0.0f;
                sq_sum_emb[c * K + f] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *emb_ptr = emb + (((long)j * 256 + v) * C + 0) * K; // emb[d][256][C][K]
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < K; f++) {
                    float val = emb_ptr[c * K + f];
                    sum_emb[c * K + f] += val;
                    sq_sum_emb[c * K + f] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = sum_emb[c * K + f];
                inter += s * s - sq_sum_emb[c * K + f];
            }
            scores[c] += 0.5f * inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```