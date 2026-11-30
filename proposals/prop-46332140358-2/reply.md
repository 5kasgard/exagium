```hypothesis
Family: label-fm (factorization machine with class-specific linear terms and shared pairwise interactions).
Why: Character prediction from 16 bytes benefits from pairwise position interactions (n-gram patterns). A factorization machine models all O(d^2) interactions via low-rank embeddings (size E=8), adding only d*256*E parameters. Inference costs ~16*C + 16*E + 120*E ops, faster than label-linear's 16*256*C. Expected to beat label-linear's 33.75% accuracy.
Failure: If interactions are not predictive or embeddings overfit, dev accuracy ≤ 0.3375.
```

```python
"""Factorization machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy.
Weights format: int32 magic 0x464D4C31, d, E, C; float32 bias[C], linear[d][256][C], embed[d][256][E], u[C]."""
import json, math, struct, sys

import numpy as np

E = 8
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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    u = np.zeros(C, np.float32)

    params = [bias, linear, embed, u]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Linear scores
            lin_scores = bias.copy()
            for j in range(d):
                lin_scores += linear[j, xb[:, j], :]   # (B, C)

            # Embeddings
            V = np.stack([embed[j, xb[:, j], :] for j in range(d)], axis=1)  # (B, d, E)
            sumV = V.sum(axis=1)                         # (B, E)
            sum_sq = (V * V).sum(axis=1)                 # (B, E)
            I = 0.5 * ((sumV * sumV).sum(axis=1) - sum_sq.sum(axis=1))  # (B,)

            scores = lin_scores + u * I[:, None]         # (B, C)

            # Softmax cross-entropy
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dS = (probs / B).astype(np.float32)          # (B, C)

            # Gradients
            dbias = dS.sum(axis=0)
            du = (dS * I[:, None]).sum(axis=0)

            dlinear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(dlinear[j], xb[:, j], dS)

            dI = (dS * u).sum(axis=1)                    # (B,)
            dembed = np.zeros_like(embed)
            for j in range(d):
                grad_Vj = dI[:, None] * (sumV - V[:, j, :])   # (B, E)
                np.add.at(dembed[j], xb[:, j], grad_Vj)

            grads = [dbias, dlinear, dembed, du]

            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, E, C)
    body = (bias.astype("<f4").tobytes() +
            linear.astype("<f4").tobytes() +
            embed.astype("<f4").tobytes() +
            u.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || E < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * C + (long)d * 256 * (C + E));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;
    const float *u = embed + (long)d * 256 * E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *V = malloc(sizeof(float) * d * E);
    float *sumV = malloc(sizeof(float) * E);
    float *sum_sq = malloc(sizeof(float) * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear scores
        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *w = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // Embeddings
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(V + j * E, e, E * sizeof(float));
        }

        // Interaction I = 0.5 * ( (sum V)^2 - sum(V^2) )
        memset(sumV, 0, E * sizeof(float));
        memset(sum_sq, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            for (int k = 0; k < E; k++) {
                float v = V[j * E + k];
                sumV[k] += v;
                sum_sq[k] += v * v;
            }
        }
        float I = 0.0f;
        for (int k = 0; k < E; k++) {
            I += sumV[k] * sumV[k] - sum_sq[k];
        }
        I *= 0.5f;

        // Add interaction term
        for (int c = 0; c < C; c++) scores[c] += u[c] * I;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```