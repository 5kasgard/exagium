```hypothesis
Family: label-fm (factorization machine with per-value embeddings).
Why it should work: Adult has 14 features (mix of ordinal/categorical) with known pairwise interactions (e.g., education×occupation, marital-status×relationship). A factorization machine captures all pairwise interactions via low-rank embeddings (k=8) while staying linear in the number of features, so it adds only ~28k parameters over label-linear. Training uses the same Adam setup and per-byte lookup tables, so inference remains fast (O(d·k) per item). If dev accuracy does not exceed label-linear's 0.8524 by at least 0.005, the extra interaction terms are not helping for this task.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Learns per-feature per-value linear weight + k-dim embedding (k=8).
Exports: int32 magic 0x464D5446, d, k, 0; float32 bias; float32 table[d][256][1+k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # tables: (d, 256, 1+K)  -- [linear_weight, embedding...]
    tables = np.zeros((d, 256, 1 + K), dtype=np.float32)
    # initialize embeddings with small random values
    tables[:, :, 1:] = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_tables = np.zeros_like(tables)
    v_tables = np.zeros_like(tables)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            linear_sum = np.zeros(B, dtype=np.float32)
            emb_sum = np.zeros((B, K), dtype=np.float32)
            emb_sq_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                p = tables[j, xb[:, j]]        # (B, 1+K)
                linear_sum += p[:, 0]
                emb_sum += p[:, 1:]
                emb_sq_sum += p[:, 1:] ** 2

            interaction = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
            logit = bias + linear_sum + interaction
            prob = 1.0 / (1.0 + np.exp(-logit))

            # gradients
            grad_logit = (prob - yb) / B        # (B,)
            grad_bias = np.sum(grad_logit)

            grad_tables = np.zeros_like(tables)
            for j in range(d):
                p = tables[j, xb[:, j]]
                # linear weight gradient
                np.add.at(grad_tables[j, :, 0], xb[:, j], grad_logit)
                # embedding gradient
                demb = grad_logit[:, None] * (emb_sum - p[:, 1:])
                np.add.at(grad_tables[j, :, 1:], xb[:, j], demb)

            # L2 regularization (skip bias)
            grad_tables += L2 * tables

            # Adam update
            t += 1
            # tables
            m_tables = beta1 * m_tables + (1 - beta1) * grad_tables
            v_tables = beta2 * v_tables + (1 - beta2) * (grad_tables * grad_tables)
            m_hat = m_tables / (1 - beta1 ** t)
            v_hat = v_tables / (1 - beta2 ** t)
            tables -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (grad_bias * grad_bias)
            m_hat_b = m_bias / (1 - beta1 ** t)
            v_hat_b = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat_b / (np.sqrt(v_hat_b) + eps)

    # write weights.bin
    # magic, d, K, reserved (0)
    header = struct.pack("<4i", 0x464D5446, d, K, 0)
    body = header + struct.pack("<f", bias) + tables.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: int32 magic(0x464D5446), d, k, reserved; float32 bias; float32 table[d][256][1+k]. */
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
    if (nw < 16 || hd[0] != 0x464D5446) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * (1 + K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *table = p;  // [d][256][1+K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = bias;
        float emb_sum[64] = {0};
        float emb_sq_sum[64] = {0};

        for (int j = 0; j < d; j++) {
            const float *row = table + ((long)j * 256 + xi[j]) * (1 + K);
            linear_sum += row[0];
            for (int f = 0; f < K; f++) {
                float v = row[1 + f];
                emb_sum[f] += v;
                emb_sq_sum[f] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (emb_sum[f] * emb_sum[f] - emb_sq_sum[f]);
        }
        float logit = linear_sum + interaction;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```