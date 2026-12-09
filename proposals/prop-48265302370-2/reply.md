```hypothesis
Family: label-fm (Factorization Machine). Learns per-feature-value embeddings (K=8) to capture all pairwise interactions in O(d*K) time. On Adult's 14 mixed-type features, FMs excel at modeling categorical interactions without one-hot explosion. Expects to beat label-linear (0.8524) at similar ~1k Ir/item cost; failure would show <0.852 accuracy or >2x linear's latency.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports: magic, d, K, C; float32 linear[C][d][256], emb[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS, K = 3e-3, 1e-4, 64, 600000, 100, 8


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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: linear[C, d, 256], emb[C, d, 256, K]
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    # Adam state
    m_lin = np.zeros_like(linear); v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb); v_emb = np.zeros_like(emb)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass
            scores = np.zeros((B, C), np.float32)
            S = np.zeros((B, C, K), np.float32)   # sum of embeddings
            Q = np.zeros((B, C, K), np.float32)   # sum of squared embeddings
            for c in range(C):
                lin = np.zeros(B, np.float32)
                for j in range(d):
                    v = xb[:, j]
                    lin += linear[c, j, v]
                    e = emb[c, j, v]              # (B, K)
                    S[:, c] += e
                    Q[:, c] += e * e
                inter = 0.5 * (np.sum(S[:, c] ** 2, axis=1) - np.sum(Q[:, c], axis=1))
                scores[:, c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            # Gradients
            grad_lin = np.zeros_like(linear)
            grad_emb = np.zeros_like(emb)
            for c in range(C):
                g = grad_scores[:, c]             # (B,)
                # Linear gradient
                for j in range(d):
                    v = xb[:, j]
                    np.add.at(grad_lin[c, j], v, g)
                # Embedding gradient
                for j in range(d):
                    v = xb[:, j]
                    e = emb[c, j, v]              # (B, K)
                    S_c = S[:, c]                 # (B, K)
                    delta = g[:, None] * (S_c - e)  # (B, K)
                    for u in range(K):
                        np.add.at(grad_emb[c, j, :, u], v, delta[:, u])

            # Adam update with L2
            t += 1
            # Linear
            grad_lin += L2 * linear
            m_lin *= 0.9; m_lin += 0.1 * grad_lin
            v_lin *= 0.999; v_lin += 0.001 * grad_lin * grad_lin
            m_hat = m_lin / (1 - 0.9 ** t)
            v_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Embeddings
            grad_emb += L2 * emb
            m_emb *= 0.9; m_emb += 0.1 * grad_emb
            v_emb *= 0.999; v_emb += 0.001 * grad_emb * grad_emb
            m_hat = m_emb / (1 - 0.9 ** t)
            v_hat = v_emb / (1 - 0.999 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x464D3132  # "FM12"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ( (long)C * d * 256 * (1 + K) );
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sum_sq = malloc(sizeof(float) * C * K);
    float score[256];  // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float lin = 0.0f;
            for (int u = 0; u < K; u++) { sum_emb[c * K + u] = 0.0f; sum_sq[c * K + u] = 0.0f; }
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                lin += linear[((long)c * d + j) * 256 + v];
                const float *e = emb + (((long)c * d + j) * 256 + v) * K;
                for (int u = 0; u < K; u++) {
                    float val = e[u];
                    sum_emb[c * K + u] += val;
                    sum_sq[c * K + u] += val * val;
                }
            }
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float s = sum_emb[c * K + u];
                inter += s * s - sum_sq[c * K + u];
            }
            score[c] = lin + 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```