```hypothesis
Family: label-fm (Factorization Machine with per-(feature,value) embeddings).
Why: Adult has 14 features with strong pairwise interactions (education×occupation, capital-gain×hours-per-week, marital-status×relationship). A rank-8 FM captures all pairwise interactions with only 14×256×8 ≈ 28K embedding params + 14×256×2 linear params, while inference needs just 14 table lookups and O(k·d) FLOPs (~250 ops/item), far cheaper than GBDT/MLP. The shared interaction term across classes regularizes well for this binary task.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2000, the interaction benefit does not justify the added complexity.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1, single thread). Learns per-(feature,value) embeddings (dim k=8) for pairwise interactions
plus per-class linear terms. Adam lr=1e-2, L2=1e-4, batch=256, epochs=20. Exports: magic 0x464D3101, d, k, C;
float32 emb[d][256][k], lin[d][256][C], bias[C]."""
import json, math, struct, sys

import numpy as np

K, SEED, LR, L2, BATCH, EPOCHS = 8, 1, 1e-2, 1e-4, 256, 20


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

    # emb[d, 256, k], lin[d, 256, C], bias[C]
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    lin = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    t = 0

    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: sum_emb[b, k] = sum_j emb[j, xb[j], :]
            sum_emb = np.zeros((bsz, K), np.float32)
            sum_emb_sq = np.zeros((bsz, K), np.float32)
            lin_term = np.zeros((bsz, C), np.float32)
            for j in range(d):
                v = xb[:, j]
                sum_emb += emb[j, v]
                sum_emb_sq += emb[j, v] ** 2
                lin_term += lin[j, v]

            interaction = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)  # (bsz,)
            scores = bias + lin_term + interaction[:, None]  # (bsz, C)

            # Softmax + CE gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            g = probs / bsz  # (bsz, C)

            # Gradients
            g_bias = g.sum(axis=0)
            G = g.sum(axis=1)  # (bsz,) sum over classes for shared interaction term

            grad_emb = np.zeros_like(emb)
            grad_lin = np.zeros_like(lin)

            for j in range(d):
                v = xb[:, j]
                # linear gradients: scatter add g[:, c] to grad_lin[j, v, c]
                for c in range(C):
                    np.add.at(grad_lin[j, :, c], v, g[:, c])
                # embedding gradients: for each factor f, add G[i] * (sum_emb[i,f] - emb[j,v,f])
                for f in range(K):
                    diff = G * (sum_emb[:, f] - emb[j, v, f])
                    np.add.at(grad_emb[j, :, f], v, diff)

            grad_bias = g_bias

            # L2 regularization
            grad_emb += L2 * emb
            grad_lin += L2 * lin
            grad_bias += L2 * bias

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (emb, grad_emb, m_emb, v_emb),
                (lin, grad_lin, m_lin, v_lin),
                (bias, grad_bias, m_bias, v_bias),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, k, C, emb, lin, bias
    magic = 0x464D3101  # 'FM1\x01'
    out = struct.pack("<4i", magic, d, K, C)
    out += emb.astype("<f4").tobytes()
    out += lin.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax).
 * Weights format: magic 0x464D3101, int32 d, k, C; float32 emb[d][256][k], lin[d][256][C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3101) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C < 1 || C > 256 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * k + (long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *lin = emb + (long)d * 256 * k;
    const float *bias = lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *emb_jv = emb + ((long)j * 256 + v) * k;
            const float *lin_jv = lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_jv[c];
            for (int f = 0; f < k; f++) {
                float e = emb_jv[f];
                sum_emb[f] += e;
                sum_emb_sq[f] += e * e;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) interaction += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        for (int c = 0; c < C; c++) scores[c] += interaction;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```