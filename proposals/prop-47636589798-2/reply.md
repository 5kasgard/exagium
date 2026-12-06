```hypothesis
Family: label-fm (factorization machine for tabular byte features).
Why: Adult has 14 mixed-type features with strong pairwise interactions (e.g., education × occupation, marital-status × relationship).
A factorization machine captures all pairwise interactions via low-rank embeddings (K=8), adding only ~32k parameters.
It should exceed label-linear (0.8524) and approach label-mlp16 (0.8591) while being faster and smaller than MLP/GBDT.
Failure: If dev accuracy ≤ 0.8524 or inference cost ≥ label-linear, the factorization adds no value.
```

```python
"""Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each feature value (0..255) with a linear weight and a K-dim embedding.
Loss: binary cross-entropy with Adam (lr=3e-3, L2=1e-4). Exports lookup tables."""
import json, math, struct, sys

import numpy as np

K = 8                 # embedding dimension
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    d = card["input"]["bytes"]          # 14
    C = card["classes"]                 # 2

    rng = np.random.default_rng(SEED)

    # Parameters:
    # w0: scalar bias
    # w_lin: (d, 256) linear weight per feature value
    # emb:   (d, 256, K) embeddings
    w0 = np.float32(0.0)
    w_lin = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w_lin)
    v_w = np.zeros_like(w_lin)
    m_e = np.zeros_like(emb)
    v_e = np.zeros_like(emb)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Gather embeddings and linear weights for the batch
            # emb_b: (B, d, K), w_b: (B, d)
            emb_b = emb[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, K)
            w_b = w_lin[np.arange(d), xb.T].T                    # (B, d)

            # FM forward
            sum_emb = emb_b.sum(axis=1)                 # (B, K)
            sum_emb_sq = (emb_b ** 2).sum(axis=1)       # (B, K)
            inter = 0.5 * ((sum_emb ** 2).sum(axis=1) - sum_emb_sq.sum(axis=1))  # (B,)
            lin = w_b.sum(axis=1) + w0                  # (B,)
            logits = lin + inter                         # (B,)

            # Binary cross-entropy gradient (sigmoid + BCE)
            # For numerical stability: max(0, -logits) + log(1 + exp(-|logits|))
            # But we need gradient: sigmoid(logits) - y
            sig = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
            grad = (sig - yb).astype(np.float32)        # (B,)

            # Gradients
            g_w0 = grad.mean()
            g_w = (grad[:, None] * np.ones((B, d))).T   # (d, B) -> sum over batch -> (d,)
            # Actually we need per feature value: scatter-add
            g_w_full = np.zeros_like(w_lin)
            for j in range(d):
                np.add.at(g_w_full[j], xb[:, j], grad)

            # Embedding gradients: g_emb = grad[:, None, None] * (sum_emb[:, None, :] - emb_b)
            # (B, d, K)
            g_emb_b = grad[:, None, None] * (sum_emb[:, None, :] - emb_b)
            g_emb_full = np.zeros_like(emb)
            for j in range(d):
                np.add.at(g_emb_full[j], xb[:, j], g_emb_b[:, j, :])

            # L2 regularization
            g_w0 += L2 * w0
            g_w_full += L2 * w_lin
            g_emb_full += L2 * emb

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w_lin
            m_w = beta1 * m_w + (1 - beta1) * g_w_full
            v_w = beta2 * v_w + (1 - beta2) * g_w_full * g_w_full
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w_lin -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # emb
            m_e = beta1 * m_e + (1 - beta1) * g_emb_full
            v_e = beta2 * v_e + (1 - beta2) * g_emb_full * g_emb_full
            m_e_hat = m_e / (1 - beta1 ** t)
            v_e_hat = v_e / (1 - beta2 ** t)
            emb -= LR * m_e_hat / (np.sqrt(v_e_hat) + eps)

    # Export weights.bin
    # Magic: 0x464D3100 ("FM1\0")
    # d, K, C
    # w0 (float32)
    # w_lin (d*256 float32)
    # emb (d*256*K float32)
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w_lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular byte features.
   ./infer weights.bin in.rec N
   Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
   Weights format: magic(4), d, K, C, w0, w_lin[d][256], emb[d][256][K] (all float32 LE). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Layout after header (16 bytes):
    // w0: 4 bytes
    // w_lin: d*256 floats
    // emb: d*256*K floats
    size_t expected = 16 + 4 + 4L*d*256 + 4L*d*256*K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = p[0];
    const float *w_lin = p + 1;
    const float *emb = w_lin + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float lin = w0;
        for (int j = 0; j < d; j++) lin += w_lin[j * 256 + xi[j]];

        // Interaction part: 0.5 * ( (sum e)^2 - sum e^2 )
        for (int kk = 0; kk < K; kk++) {
            sum_emb[kk] = 0.0f;
            sum_emb_sq[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = e[kk];
                sum_emb[kk] += v;
                sum_emb_sq[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk];
        }
        inter *= 0.5f;

        float logit = lin + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```