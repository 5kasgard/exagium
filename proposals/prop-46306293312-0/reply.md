```hypothesis
Family: label-fm (Factorization Machine). Adult has strong pairwise interactions (education×occupation, marital×relationship) that linear models miss. FM adds a rank-k embedding per feature-value (14×256×k params) capturing all pairwise interactions in O(14k) time. With k=8 it adds ~29K params and ~350 ops/item—comparable to label-linear cost—but should gain 0.5-1% accuracy. If dev accuracy ≤0.853 or Ir/item >1000, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Encodes each of the d=14 bytes as a categorical value (0-255).
Learns linear weight w[j,v] and k-dim embedding v[j,v] per (feature,value). Score = bias + Σ w + ½ Σ_f (Σ v_f)² - Σ v_f².
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(800000/n)). Exports: magic, d, k, C, bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 800000, 50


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
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier init
    scale_lin = math.sqrt(6.0 / (d * 256))
    scale_emb = math.sqrt(6.0 / (d * 256 * K))
    linear = (rng.uniform(-1, 1, (d, 256)) * scale_lin).astype(np.float32)
    embed  = (rng.uniform(-1, 1, (d, 256, K)) * scale_emb).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_part = np.sum(linear[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            sum_v  = np.zeros((bsz, K), np.float32)
            sum_v2 = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = embed[j, xb[:, j]]          # (bsz, K)
                sum_v  += v
                sum_v2 += v * v
            fm_part = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (bsz,)
            logits = bias + lin_part + fm_part

            # gradient of binary cross-entropy with logits
            # sigmoid(logits) - y
            sig = 1.0 / (1.0 + np.exp(-logits))
            grad = (sig - yb).astype(np.float32)  # (bsz,)

            # backward
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                # linear grad
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_lin[j, v] = grad[mask].mean()
                # embedding grad
                # d/dv_f = grad * (sum_v_f - v_f)
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_emb[j, v] = (grad[mask][:, None] * (sum_v[mask] - embed[j, v])).mean(axis=0)

            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            t += 1
            beta1, beta2 = 0.9, 0.999
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + 1e-8)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + 1e-8)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + 1e-8)

    # pack weights: magic, d, K, C, bias, linear[d][256], embed[d][256][K]
    magic = 0x464D0001  # "FM\x00\x01"
    out = struct.pack("<4if", magic, d, K, C, bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). Weights: magic, d, K, C, bias, linear[d][256], embed[d][256][K]. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t K = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    float bias = *(float*)(wb + 16);
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float*)(wb + 20);
    const float *embed  = (const float*)(wb + 20 + 4L * d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *ev = embed + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = ev[f];
                sum_v[f]  += val;
                sum_v2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```