```hypothesis
Family: label-fm (Factorization Machine with per-column-per-value embeddings).
Why: Adult has 14 categorical/ordinal columns with known pairwise interactions (e.g., education×occupation, marital×sex). A degree-2 FM captures all pairwise interactions in O(d·K) time (K=8 latent factors) using the raw 14-byte records directly—no feature expansion needed. This should lift accuracy above label-linear's 0.8524 (target ~0.86) while keeping inference cost ~2× linear (~1500 Ir/item), well below label-mlp16's 2325 Ir/item.
Failure signal: dev accuracy ≤ 0.8524 or instructions/item > 2000.
```
```python
"""label-fm: Factorization Machine for tabular byte records.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 W[C][d][256], V[C][d][256][K], bias[C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params: W[C,d,256], V[C,d,256,K], bias[C]
    W = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, V, bias]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward: logits[B, C]
            logits = np.tile(bias, (B, 1))
            for j in range(d):
                logits += W[:, j, xb[:, j]].T   # (C,B) -> (B,C)

            # FM part
            for c in range(C):
                sum_v = np.zeros((B, K), np.float32)
                for j in range(d):
                    sum_v += V[c, j, xb[:, j], :]
                sum_v2 = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = V[c, j, xb[:, j], :]
                    sum_v2 += v * v
                fm = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
                logits[:, c] += fm

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # gradients
            grad_bias = grad_logits.sum(axis=0)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                for c in range(C):
                    np.add.at(grad_W[c, j], xj, grad_logits[:, c])

            for c in range(C):
                # precompute sum_v per sample for this class
                sum_v = np.zeros((B, K), np.float32)
                for j in range(d):
                    sum_v += V[c, j, xb[:, j], :]
                for j in range(d):
                    xj = xb[:, j]
                    v = V[c, j, xj, :]                 # (B, K)
                    g = (sum_v - v) * grad_logits[:, c, np.newaxis]  # (B, K)
                    np.add.at(grad_V[c, j], xj, g)

            # L2
            grad_W += L2 * W
            grad_V += L2 * V
            grad_bias += L2 * bias

            # Adam update
            t += 1
            grads = [grad_W, grad_V, grad_bias]
            for p, gr, (m, v) in zip(params, grads, states):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    MAGIC = 0x464D4C31
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d=14 raw bytes. Output: 1 byte class (0/1). */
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
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 + (long)C * d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)C * d * 256;
    const float *bias = V + (long)C * d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float s = bias[c];
            /* linear */
            for (int j = 0; j < d; j++) {
                s += W[((long)c * d + j) * 256 + xi[j]];
            }
            /* FM */
            for (int f = 0; f < K; f++) {
                float sum_v = 0.0f, sum_v2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = V[(((long)c * d + j) * 256 + xi[j]) * K + f];
                    sum_v += v;
                    sum_v2 += v * v;
                }
                s += 0.5f * (sum_v * sum_v - sum_v2);
            }
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```