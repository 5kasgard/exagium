```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has 14 features (6 ordinal, 8 categorical) where pairwise interactions (e.g., education×occupation) are known to be predictive. A factorization machine models all pairwise interactions via low-rank embeddings (k=8), adding only ~30k parameters over linear. It is strictly more expressive than logistic regression but inference is O(d·k) ~ 112 FLOPs/item, far cheaper than GBDT/MLP.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the approach does not deliver.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D0001, int32 d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
K = 8                # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 12
MAGIC = 0x464D0001  # "FM" + version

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0/1
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = 0.0
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward
            logits = bias + linear[np.arange(d), xb.T].sum(axis=0)  # (b,)
            sum_v = np.zeros((b, K), dtype=np.float32)
            sum_sq = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                v = emb[j, xb[:, j], :]   # (b, K)
                sum_v += v
                sum_sq += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
            logits += inter
            p = 1.0 / (1.0 + np.exp(-logits))
            g = p - yb                   # (b,) gradient of BCE w.r.t logit

            # Gradients
            dbias = g.mean()
            dlinear = np.zeros_like(linear)
            demb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(dlinear[j], vals, g)
                # embedding gradient
                for i in range(b):
                    val = vals[i]
                    diff = sum_v[i] - emb[j, val]   # (K,)
                    demb[j, val] += g[i] * diff
            dlinear /= b
            demb /= b
            # L2
            dlinear += L2 * linear
            demb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * dlinear * dlinear
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, C; bias; linear[d*256]; emb[d*256*K]
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0/1). */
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
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x464D0001) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb+4);
    int32_t K = *(int32_t*)(wb+8);
    int32_t C = *(int32_t*)(wb+12);
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L*d*256 + 4L*d*256*K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float*)(wb + 16);
    float bias = *p++;
    const float *linear = p; p += (long)d * 256;
    const float *emb = p;      // size d*256*K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            logit += linear[(long)j * 256 + val];
            const float *e = emb + ((long)j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float v = e[f];
                sum_v[f] += v;
                sum_sq[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_v[f];
            inter += sv * sv - sum_sq[f];
        }
        logit += 0.5f * inter;
        unsigned char pred = (logit >= 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```