```hypothesis
Factorization Machine (label-fm) with rank-4 embeddings captures pairwise feature interactions crucial for tabular data like Adult. It beats label-linear (0.8524) by modeling feature crosses (e.g., education×occupation) with only O(d·k) extra params, and matches label-mlp16 (0.8591) at lower inference cost (no hidden layer, just embedding sums). If dev accuracy ≤0.8524 or latency >label-linear, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Learns per-feature-value linear weights and
k-dim embeddings; logit = bias + Σ w_j(x_j) + ½ Σ_f [(Σ_j e_jf(x_j))² - Σ_j e_jf(x_j)²].
Exports: magic 0x464D31, d, k, C; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # params: bias (1), linear[d,256], embed[d,256,K]
    bias = np.float32(0.0)
    linear = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    embed = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    n = X.shape[0]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # forward
            lin_part = bias + np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (B,)
            emb_sums = np.zeros((B, K), np.float32)
            emb_sq_sums = np.zeros((B, K), np.float32)
            for j in range(d):
                e = embed[j, xb[:, j]]  # (B, K)
                emb_sums += e
                emb_sq_sums += e * e
            fm_part = 0.5 * np.sum(emb_sums * emb_sums - emb_sq_sums, axis=1)
            logit = lin_part + fm_part  # (B,)

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))  # (B,)
            grad_logit = (p - yb).astype(np.float32) / B  # (B,)

            # gradients
            g_bias = np.sum(grad_logit)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            # linear grad
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_lin[j, v] = np.sum(grad_logit[mask])

            # embed grad: d/dE_jf = grad_logit * (emb_sums_f - E_jf)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        # (B_mask, K)
                        diff = emb_sums[mask] - embed[j, v]  # broadcasting
                        g_emb[j, v] = np.sum(grad_logit[mask][:, None] * diff, axis=0)

            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            t += 1
            # Adam updates
            bias_c = 1 - beta1 ** t
            bias_c2 = 1 - beta2 ** t
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / bias_c) / (np.sqrt(v_bias / bias_c2) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / bias_c) / (np.sqrt(v_lin / bias_c2) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= LR * (m_emb / bias_c) / (np.sqrt(v_emb / bias_c2) + eps)

    # pack weights: magic, d, K, C, bias, linear[d][256], embed[d][256][K]
    out = struct.pack("<4if", 0x464D31, d, K, C, bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (0-255 per feature). Output: 1 byte class (0/1).
 * Weights: magic 0x464D31, int32 d, K, C; float32 bias, linear[d][256], embed[d][256][K]. */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], K = hdr[2], C = hdr[3];
    if (C != 2 || K < 1 || K > 16 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 16);
    float bias = *p++;                       // bias
    const float *linear = p; p += d * 256;   // linear[d][256]
    const float *embed = p;                  // embed[d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(K, sizeof(float));
    float *emb_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int f = 0; f < K; f++) { emb_sum[f] = 0.0f; emb_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(size_t)j * 256 + v];
            const float *e = embed + ((size_t)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                emb_sum[f] += val;
                emb_sq_sum[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (emb_sum[f] * emb_sum[f] - emb_sq_sum[f]);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```