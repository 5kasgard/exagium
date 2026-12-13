```hypothesis
Factorization Machine (FM) with rank-4 embeddings captures pairwise feature interactions crucial for tabular data like Adult, while adding only O(d*K) inference cost over linear models. The factorized interaction term (0.5*[(sum v_i)^2 - sum v_i^2]) computes all pairwise interactions in O(K) per feature. Fixed hyperparameters (K=4, same Adam schedule as label-linear) avoid tuning-split leakage. If dev accuracy ≤0.8524 (label-linear), pairwise interactions are insufficient or rank-4 is too constrained for this task.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    enc_dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]
            enc.append(E)
            enc_dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            enc_dims.append(len(vals))

    k_total = sum(enc_dims)

    W_lin = (rng.uniform(-1, 1, (k_total, C)) * math.sqrt(6.0 / k_total)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k_total, K)) * math.sqrt(6.0 / k_total)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W_lin, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    def softmax_grad(logits, yy):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]

            linear_logits = z @ W_lin + b
            emb = z @ V
            interaction = 0.5 * (emb.sum(axis=1)**2 - (emb**2).sum(axis=1))
            logits = linear_logits + interaction[:, None]

            g = softmax_grad(logits, yy)
            g_sum = g.sum(axis=1)
            emb_sum = emb.sum(axis=1, keepdims=True)
            dL_demb = g_sum[:, None] * (emb_sum - emb)

            grads = [
                z.T @ g + L2 * W_lin,
                z.T @ dL_demb + L2 * V,
                g.sum(axis=0)
            ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    LinPart = np.zeros((d, 256, C), dtype=np.float32)
    EmbPart = np.zeros((d, 256, K), dtype=np.float32)
    offset = 0
    for j in range(d):
        dim = enc_dims[j]
        W_lin_j = W_lin[offset:offset+dim]
        V_j = V[offset:offset+dim]
        LinPart[j] = enc[j].astype(np.float32) @ W_lin_j
        EmbPart[j] = enc[j].astype(np.float32) @ V_j
        offset += dim

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += LinPart.astype("<f4").tobytes()
    out += EmbPart.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *LinPart = (const float *)(hd + 4);
    const float *EmbPart = LinPart + (long)d * 256 * C;
    const float *bias = EmbPart + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *linear_sum = calloc(C, sizeof(float));
    float *emb_sum = calloc(K, sizeof(float));
    float *emb_sq_sum = calloc(K, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) linear_sum[c] = bias[c];
        for (int u = 0; u < K; u++) { emb_sum[u] = 0.0f; emb_sq_sum[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = LinPart + ((long)j * 256 + v) * C;
            const float *emb = EmbPart + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) linear_sum[c] += lin[c];
            for (int u = 0; u < K; u++) {
                float e = emb[u];
                emb_sum[u] += e;
                emb_sq_sum[u] += e * e;
            }
        }

        float interaction = 0.0f;
        for (int u = 0; u < K; u++) interaction += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        interaction *= 0.5f;

        for (int c = 0; c < C; c++) scores[c] = linear_sum[c] + interaction;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```