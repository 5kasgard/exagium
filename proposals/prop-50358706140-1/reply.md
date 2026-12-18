```hypothesis
Factorization Machine (FM) with per-class embeddings for pairwise interactions. The 14 input bytes are treated as categorical features (256 values each). The model learns a linear weight and a 4-d embedding per (feature, value, class). Interactions are summed via the efficient identity sum_{i<j} <v_i, v_j> = 0.5*(||sum v_i||^2 - sum ||v_i||^2). This captures non-linear feature interactions better than linear models while keeping inference at O(d*K) (d=14, K=4). If dev accuracy does not exceed 0.8664 (label-gbdt) or inference cost exceeds ~1000 Ir/item, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameters (fixed, no tuning on the tuning split for simplicity)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 4           # embedding dimension
MAGIC = 0x464D5F32  # "FM_2"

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
    n, d = X.shape
    C = card["classes"]
    assert d == 14 and C == 2

    rng = np.random.default_rng(SEED)
    # parameters: linear [C, d, 256], embed [C, d, 256, K], bias [C]
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    embed  = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    bias   = np.zeros(C, dtype=np.float32)

    params = [linear, embed, bias]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # forward
            logits = np.zeros((B, C), dtype=np.float32)
            for c in range(C):
                logits[:, c] = bias[c]
                # linear part
                for j in range(d):
                    logits[:, c] += linear[c, j, xb[:, j]]
                # FM part
                S = np.zeros((B, K), dtype=np.float32)
                S_sq = np.zeros(B, dtype=np.float32)
                for j in range(d):
                    emb = embed[c, j, xb[:, j]]   # (B, K)
                    S += emb
                    S_sq += (emb * emb).sum(axis=1)
                fm = 0.5 * ((S * S).sum(axis=1) - S_sq)
                logits[:, c] += fm

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B   # (B, C)

            # gradients
            grad_linear = np.zeros_like(linear)
            grad_embed  = np.zeros_like(embed)
            grad_bias   = np.zeros_like(bias)

            for c in range(C):
                g = grad_logits[:, c]   # (B,)
                grad_bias[c] = g.sum()
                # linear grad
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(grad_linear[c, j], vals, g)
                # embed grad
                # recompute S for this class
                S = np.zeros((B, K), dtype=np.float32)
                for j in range(d):
                    S += embed[c, j, xb[:, j]]
                for j in range(d):
                    emb = embed[c, j, xb[:, j]]   # (B, K)
                    # d(fm)/d(emb) = S - emb
                    diff = (S - emb) * g[:, None]   # (B, K)
                    for k in range(K):
                        np.add.at(grad_embed[c, j, :, k], xb[:, j], diff[:, k])

            # L2 regularization
            grad_linear += L2 * linear
            grad_embed  += L2 * embed
            grad_bias   += L2 * bias

            grads = [grad_linear, grad_embed, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    # header: magic, d, C, K
    out = struct.pack("<4i", MAGIC, d, C, K)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D5F32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 14 || C != 2 || K != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed  = linear + C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            acc[c] = bias[c];
            memset(S, 0, K * sizeof(float));
            float S_sq = 0.0f;

            for (int j = 0; j < d; j++) {
                int v = xi[j];
                acc[c] += linear[((c * d + j) * 256 + v)];
                const float *emb = embed + ((c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    S[kk] += emb[kk];
                    S_sq += emb[kk] * emb[kk];
                }
            }
            float dotSS = 0.0f;
            for (int kk = 0; kk < K; kk++) dotSS += S[kk] * S[kk];
            acc[c] += 0.5f * (dotSS - S_sq);
        }

        unsigned char best = 0;
        if (acc[1] > acc[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```