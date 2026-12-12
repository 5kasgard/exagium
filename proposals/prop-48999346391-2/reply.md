```hypothesis
Factorization machine with 2D embeddings (label-fm2) captures pairwise feature interactions
while keeping inference cost O(d^2·K) with K=2. On this discretized tabular data, low-rank
interactions should beat pure linear (label-linear) without the cost of GBDT/MLP.
Failure: dev accuracy ≤ label-linear (0.8524) or inference cost > 2× label-linear.
```

```python
"""Factorization machine (degree-2, embedding dim K=2) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3231, d, C, K; float32 linear[d][256][C], emb[d][256][C][K], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 2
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, C, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [linear, emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: scores [bsz, C]
            scores = bias.astype(np.float32).copy()
            scores += linear[:, xb, :].sum(axis=1)  # linear term

            # pairwise interactions
            for j in range(d):
                for k in range(j + 1, d):
                    ej = emb[j, xb[:, j], :, :]   # [bsz, C, K]
                    ek = emb[k, xb[:, k], :, :]
                    scores += (ej * ek).sum(axis=2)   # [bsz, C]

            # softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = probs / bsz   # [bsz, C]

            # gradients
            g_bias = grad_scores.sum(axis=0).astype(np.float32)

            g_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_linear[j], xb[:, j], grad_scores)

            g_emb = np.zeros_like(emb)
            for j in range(d):
                for k in range(j + 1, d):
                    ej = emb[j, xb[:, j], :, :]
                    ek = emb[k, xb[:, k], :, :]
                    # grad wrt ej: grad_scores[:, :, None] * ek
                    # grad wrt ek: grad_scores[:, :, None] * ej
                    gs = grad_scores[:, :, None]  # [bsz, C, 1]
                    np.add.at(g_emb[j], xb[:, j], gs * ek)
                    np.add.at(g_emb[k], xb[:, k], gs * ej)

            # L2 regularization
            g_linear += L2 * linear
            g_emb += L2 * emb
            g_bias += L2 * bias

            grads = [g_linear, g_emb, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, C, K)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization machine (degree-2, embedding dim K=2) inference.
 * ./infer weights.bin in.rec N
 * Each input record = d bytes; output = 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256 * C;
    const float *bias = emb + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        /* linear term */
        for (int j = 0; j < d; j++) {
            const float *w = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        /* pairwise interactions */
        for (int j = 0; j < d; j++) {
            const float *ej = emb + ((long)j * 256 + xi[j]) * C * K;
            for (int k = j + 1; k < d; k++) {
                const float *ek = emb + ((long)k * 256 + xi[k]) * C * K;
                for (int c = 0; c < C; c++) {
                    float dot = ej[c * K + 0] * ek[c * K + 0] + ej[c * K + 1] * ek[c * K + 1];
                    scores[c] += dot;
                }
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```