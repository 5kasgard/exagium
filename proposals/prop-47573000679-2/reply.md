```hypothesis
Factorization Machine (FM) with rank-8 latent vectors for pairwise feature interactions.
Adult income benefits from feature crosses (e.g., education×occupation, marital-status×relationship) which logistic regression misses. FM models all pairwise interactions via low-rank factorization, adding only ~28K parameters. It should beat label-linear (0.8524) and approach label-gbdt (0.8664) at near-linear inference cost. If dev accuracy ≤ 0.855, the interactions aren't helping enough.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Binary logistic FM with rank k=8, Adam lr=1e-2, L2=1e-4.
Weights: magic 0x464D3130, d, k; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # FM parameters: w0 (scalar), w (d*256), V (d*256, K)
    nf = d * 256
    w0 = np.float32(0.0)
    w = np.zeros(nf, dtype=np.float32)
    V = (rng.normal(0, 0.01, (nf, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # Precompute feature indices for each example: (n, d) -> (n, d) flattened index = col*256 + val
    feat_idx = X.astype(np.int32)
    feat_idx += (np.arange(d, dtype=np.int32) * 256)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            idx_f = feat_idx[idx]          # (B, d)
            yy = y[idx].astype(np.float32) # (B,)

            # Forward: compute logits for batch
            # linear part
            lin = w0 + np.sum(w[idx_f], axis=1)  # (B,)
            # interaction part: 0.5 * sum_k ( (sum_i v_ik)^2 - sum_i v_ik^2 )
            V_batch = V[idx_f]                   # (B, d, K)
            sum_V = np.sum(V_batch, axis=1)      # (B, K)
            sum_V2 = np.sum(V_batch * V_batch, axis=1)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)
            logits = lin + inter                   # (B,)

            # Logistic loss gradient: sigmoid(logits) - y
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy                          # (B,)

            # Gradients
            g_w0 = np.mean(grad)
            # Linear weights: for each active feature, add grad[b]
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_f.ravel(), np.repeat(grad, d))
            g_w /= BATCH
            g_w += L2 * w

            # V gradients: for each active feature (b, j), for each k:
            # d inter / d v_ijk = grad[b] * (sum_V[b,k] - v_ijk)
            g_V = np.zeros_like(V)
            # sum_V shape (B, K), V_batch (B, d, K), grad (B,)
            # We need to scatter: for each (b,j), g_V[idx_f[b,j], :] += grad[b] * (sum_V[b] - V_batch[b,j])
            diff = grad[:, None, None] * (sum_V[:, None, :] - V_batch)  # (B, d, K)
            np.add.at(g_V, idx_f.ravel(), diff.reshape(-1, K))
            g_V /= BATCH
            g_V += L2 * V

            # Adam updates
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * g_w0
            v_w0 = 0.999 * v_w0 + 0.001 * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (math.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * g_V
            v_V = 0.999 * v_V + 0.001 * g_V * g_V
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, k, w0, w, V (all float32 little-endian)
    out = struct.pack("<3i", 0x464D3130, d, K)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1).
 * Weights: magic 0x464D3130, int32 d, k; float32 w0, w[d*256], V[d*256*k]. */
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
    if (nw < 12 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    int nf = d * 256;
    long expected = 12 + 4L * (1 + nf + (long)nf * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 3);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = p + 1 + nf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            lin += w[idx];
            const float *v = V + (long)idx * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_V[f] += vf;
                sum_V2[f] += vf * vf;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_V[f] * sum_V[f] - sum_V2[f];
        inter *= 0.5f;

        float logit = lin + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```