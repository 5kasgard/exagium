```hypothesis
A factorization machine (FM) with class-specific embeddings captures pairwise feature interactions
while staying tiny and fast. The Adult task has 14 categorical/ordinal columns with 256 values each;
an FM with embedding dim k=4 adds only ~36k parameters (vs ~7k for linear) and computes in O(d·k)
per item. It should beat label-linear (0.8524) on accuracy while keeping inference well under 1k
instructions/item. If dev accuracy ≤ 0.8524 or instructions/item > 1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only. Exports per-class linear weights and
per-class per-column per-value embeddings (k=4). Format: magic 0x464D5F31, d, k, C; float32
W[C][d][256], V[C][d][256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, K = 1, 3e-3, 1e-4, 64, 600000, 100, 4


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

    # Parameters: W[C, d, 256], V[C, d, 256, K]
    W = np.zeros((C, d, 256), dtype=np.float32)
    V = (rng.uniform(-1, 1, (C, d, 256, K)) * math.sqrt(6.0 / (256 + K))).astype(np.float32)

    params = [W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(scores, yy):
        # scores: (batch, C), yy: (batch,)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs.astype(np.float32) / len(yy)  # (batch, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward pass
            # linear: (bsz, C)
            linear = np.zeros((bsz, C), dtype=np.float32)
            for c in range(C):
                for j in range(d):
                    linear[:, c] += W[c, j, xb[:, j]]

            # interaction: (bsz, C)
            inter = np.zeros((bsz, C), dtype=np.float32)
            for c in range(C):
                # sum of embeddings and sum of squares per example
                sum_emb = np.zeros((bsz, K), dtype=np.float32)
                sum_sq = np.zeros((bsz, K), dtype=np.float32)
                for j in range(d):
                    emb = V[c, j, xb[:, j]]  # (bsz, K)
                    sum_emb += emb
                    sum_sq += emb * emb
                inter[:, c] = 0.5 * np.sum(sum_emb * sum_emb - sum_sq, axis=1)

            scores = linear + inter
            g = softmax_grad(scores, yb)  # (bsz, C)

            # Gradients
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            for c in range(C):
                gc = g[:, c]  # (bsz,)
                # linear grad
                for j in range(d):
                    np.add.at(grad_W[c, j], xb[:, j], gc)
                # interaction grad
                # For each example, compute S = sum_emb, then grad_emb = gc * (S - emb)
                sum_emb = np.zeros((bsz, K), dtype=np.float32)
                for j in range(d):
                    sum_emb += V[c, j, xb[:, j]]
                for j in range(d):
                    emb = V[c, j, xb[:, j]]
                    gemb = (gc[:, None] * (sum_emb - emb)).astype(np.float32)
                    np.add.at(grad_V[c, j], xb[:, j], gemb)

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V

            grads = [grad_W, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax of two scores). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K != 4 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + C * d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {0.0f, 0.0f};
        float sum_emb[2][4] = {{0}};
        float sum_sq[2][4] = {{0}};

        // linear part and accumulate embeddings
        for (int c = 0; c < 2; c++) {
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score[c] += W[(c * d + j) * 256 + v];
                const float *emb = V + ((c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float e = emb[kk];
                    sum_emb[c][kk] += e;
                    sum_sq[c][kk] += e * e;
                }
            }
        }
        // interaction part
        for (int c = 0; c < 2; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = sum_emb[c][kk];
                inter += 0.5f * (s * s - sum_sq[c][kk]);
            }
            score[c] += inter;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```