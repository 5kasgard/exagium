```hypothesis
Family: label-fm (Factorization Machine with tiny latent dim k=8).
Why: Adult has 14 mixed-type features; pairwise interactions matter but full MLP is overkill.
An FM captures all pairwise interactions in O(k·d) time/params (d=14, k=8 → ~32k params).
It should beat label-linear (0.8524) by modeling feature crosses, while staying faster than label-mlp16.
Failure sign: dev accuracy ≤ 0.8524 or inference cost ≥ label-linear.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format: magic 0x464D3100, int32 d,k,C; float32 linear[d][256], embed[d][256][k], W2[3][C], b2[C]."""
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    W2 = (rng.normal(0, 0.01, (3, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [linear, embed, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            lin_sum = np.zeros(B, dtype=np.float32)
            emb_sum = np.zeros((B, K), dtype=np.float32)
            emb_sq_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                lin_sum += linear[j, vals]
                e = embed[j, vals]                 # (B, K)
                emb_sum += e
                emb_sq_sum += e * e

            interaction = 0.5 * ((emb_sum * emb_sum).sum(axis=1) - emb_sq_sum.sum(axis=1))
            v = np.column_stack([np.ones(B, np.float32), lin_sum, interaction])   # (B, 3)
            logits = v @ W2 + b2                                               # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # gradients
            g_W2 = v.T @ probs                              # (3, C)
            g_b2 = probs.sum(axis=0)                        # (C,)
            g_v = probs @ W2.T                              # (B, 3)
            g_lin = g_v[:, 1]                               # (B,)
            g_inter = g_v[:, 2]                             # (B,)

            # backprop to embeddings
            g_emb_sum = g_inter[:, None] * emb_sum          # (B, K)
            g_emb = np.zeros((d, 256, K), dtype=np.float32)
            g_lin_tab = np.zeros((d, 256), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                # linear gradients
                np.add.at(g_lin_tab[j], vals, g_lin)
                # embedding gradients
                # g_emb_sum contributes to each feature's embedding equally
                np.add.at(g_emb[j], vals, g_emb_sum)
                # subtract the diagonal part: -0.5 * g_inter * 2 * e = -g_inter * e
                e = embed[j, vals]
                np.add.at(g_emb[j], vals, -g_inter[:, None] * e)

            # L2 regularization
            g_lin_tab += L2 * linear
            g_emb += L2 * embed
            g_W2 += L2 * W2
            g_b2 += L2 * b2

            grads = [g_lin_tab, g_emb, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights layout: magic, d, k, C; linear[d][256]; embed[d][256][k]; W2[3][C]; b2[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L
        + 4L * d * 256                     // linear
        + 4L * d * 256 * K                 // embed
        + 4L * 3 * C                       // W2
        + 4L * C;                          // b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + d * 256;
    const float *W2 = embed + d * 256 * K;
    const float *b2 = W2 + 3 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb_sum[16];  // K <= 16 in practice
    float emb_sq_sum[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        for (int u = 0; u < K; u++) { emb_sum[u] = 0.0f; emb_sq_sum[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            lin_sum += linear[j * 256 + val];
            const float *e = embed + (j * 256 + val) * K;
            for (int u = 0; u < K; u++) {
                float ev = e[u];
                emb_sum[u] += ev;
                emb_sq_sum[u] += ev * ev;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        inter *= 0.5f;

        float v[3] = {1.0f, lin_sum, inter};
        float scores[2] = {b2[0], b2[1]};
        for (int c = 0; c < C; c++) {
            scores[c] += v[0] * W2[0 * C + c] + v[1] * W2[1 * C + c] + v[2] * W2[2 * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```