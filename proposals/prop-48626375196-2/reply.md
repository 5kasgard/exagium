```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). Adult income classification benefits from feature interactions (e.g., education×occupation, marital-status×sex). A low-rank FM captures all pairwise interactions in O(d·k) time using the identity Σ_{i<j}⟨v_i,v_j⟩ = ½(‖Σv_i‖² - Σ‖v_i‖²). With k=8 embeddings per feature-value per class, it adds ~115K params vs label-linear's ~7K, but inference remains ~2k FLOPs/item. It should beat label-linear (0.8524) by modeling interactions; if it doesn't, either interactions don't help or k=8 is insufficient.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise low-rank interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian): uint32 magic=0x464D4C31, int32 d, k, C;
float32 linear[d][256][C], bias[C], emb[d][256][k][C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed for determinism)
K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 30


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)

    # Adam state
    params = [linear, bias, emb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            scores = np.tile(bias, (bsz, 1))  # (bsz, C)
            # Linear part
            for f in range(d):
                scores += linear[f, xb[:, f], :]
            # FM part per class
            for c in range(C):
                e = emb[:, xb.T, :, c].transpose(1, 0, 2)  # (bsz, d, K)
                sum_e = e.sum(axis=1)                 # (bsz, K)
                sum_sq = (e * e).sum(axis=1)          # (bsz, K)
                fm = 0.5 * ((sum_e * sum_e).sum(axis=1) - sum_sq.sum(axis=1))
                scores[:, c] += fm

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = probs / bsz  # (bsz, C)

            # Gradients
            g_linear = np.zeros_like(linear)
            g_bias = grad_scores.sum(axis=0)
            g_emb = np.zeros_like(emb)

            # Linear grads
            for f in range(d):
                np.add.at(g_linear[f], xb[:, f], grad_scores)

            # Embedding grads
            for c in range(C):
                e = emb[:, xb.T, :, c].transpose(1, 0, 2)  # (bsz, d, K)
                sum_e = e.sum(axis=1, keepdims=True)       # (bsz, 1, K)
                # dFM/de_f = sum_e - e_f  (broadcast)
                grad_e = grad_scores[:, c:c+1, np.newaxis] * (sum_e - e)  # (bsz, d, K)
                for f in range(d):
                    np.add.at(g_emb[f, :, :, c], xb[:, f], grad_e[:, f, :])

            # L2 regularization
            g_linear += L2 * linear
            g_emb += L2 * emb

            # Adam update
            grads = [g_linear, g_bias, g_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += linear.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0-255). Output: 1 byte class (argmax). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t K = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 256 * C * 4       // linear
        + (size_t)C * 4                 // bias
        + (size_t)d * 256 * K * C * 4;  // emb
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float*)(wb + 16);
    const float *linear = p; p += (size_t)d * 256 * C;
    const float *bias = p; p += C;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = bias[0]; scores[1] = bias[1];

        // Linear part
        for (int f = 0; f < d; f++) {
            const float *lf = linear + ((size_t)f * 256 + xi[f]) * C;
            scores[0] += lf[0];
            scores[1] += lf[1];
        }

        // FM part per class using (||sum||^2 - sum||^2)/2
        for (int c = 0; c < C; c++) {
            float sum_emb[64] = {0};
            float sum_sq[64] = {0};
            for (int f = 0; f < d; f++) {
                const float *ef = emb + (((size_t)f * 256 + xi[f]) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) {
                    float v = ef[kk * C];
                    sum_emb[kk] += v;
                    sum_sq[kk] += v * v;
                }
            }
            float fm = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                fm += sum_emb[kk] * sum_emb[kk] - sum_sq[kk];
            }
            scores[c] += 0.5f * fm;
        }

        best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```