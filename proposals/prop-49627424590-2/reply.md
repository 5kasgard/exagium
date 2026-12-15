```hypothesis
Factorization Machine (FM) with per-field-value embeddings: each of the 14 columns has 256 quantized values, each gets a linear weight and k-dim embedding. Pairwise interactions computed in O(d*k) via (sum e)^2 - sum(e^2) trick. Captures non-linear feature interactions missed by linear model; inference is ~14*k FLOPs (k=8 → ~112 ops), far faster than MLP. Expect dev accuracy >0.855 (beats linear 0.8524) at <1000 Ir/item. Fails if interactions are negligible or k too small.
```
```python
"""Factorization Machine for tabular label tasks: per-field-value linear weight + embedding.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, Adam, logistic loss, L2 reg.
Exports: magic 0x464D3100, d, k, C; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-5, 256, 30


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
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params: bias, linear[d,256], embed[d,256,K]
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias = v_bias = np.float32(0.0)
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # forward
            # linear part: bias + sum_j linear[j, xb[:,j]]
            lin_part = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # [B]
            # interaction: 0.5 * sum_k ( (sum_j e_{j,xj,k})^2 - sum_j e_{j,xj,k}^2 )
            e = embed[np.arange(d)[:, None], xb.T]          # [d, B, K]
            sum_e = np.sum(e, axis=0)                       # [B, K]
            sum_e_sq = np.sum(e * e, axis=0)                # [B, K]
            inter = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)  # [B]
            logits = lin_part + inter                       # [B]

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))               # [B]
            grad = p - yb                                   # [B], dL/dlogit

            # gradients
            g_bias = np.mean(grad)
            # linear grad: for each j, scatter-add grad[b] to linear[j, xb[b,j]]
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad)
            g_lin /= B
            g_lin += L2 * linear

            # embed grad: for each j,k: sum_b grad[b] * (sum_e[b,k] - e[j,xb[b,j],k])
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]                             # [B]
                e_j = e[j]                                  # [B, K]
                # grad[b] * (sum_e[b] - e_j[b]) -> [B, K]
                g = grad[:, None] * (sum_e - e_j)           # [B, K]
                # scatter add per value
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_emb[j, v] = np.sum(g[mask], axis=0)
            g_emb /= B
            g_emb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            embed -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column, value 0..255). Output: 1 byte class (0/1).
 * Weights: magic 0x464D3100, int32 d, K, C; float32 bias, linear[d*256], embed[d*256*K]. */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * K);
    float *sum_e_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int j = 0; j < K; j++) { sum_e[j] = 0.0f; sum_e_sq[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float ek = e[kk];
                sum_e[kk] += ek;
                sum_e_sq[kk] += ek * ek;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float se = sum_e[kk];
            inter += 0.5f * (se * se - sum_e_sq[kk]);
        }
        float score = lin_sum + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```