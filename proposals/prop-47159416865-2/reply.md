```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which suits the Adult dataset's mix of ordinal and categorical features. With 14 fields and 256 values each, a rank-8 FM adds only ~130 KB and computes in O(14*8) per item, far cheaper than GBDT/MLP. If dev accuracy does not exceed 0.855 (label-linear + 0.003), the interaction modeling is insufficient for this task.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with rank k embeddings per field-value, linear per field-value, and global bias.
Adam lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Exports: magic 0x464D2031, d, k, C=1; float32 w0, lin[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # parameters
    w0 = np.float32(0.0)
    lin = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            lin_sum = np.sum(lin[np.arange(d), xb.T], axis=0)                # (B,)
            emb_b = emb[np.arange(d), xb.T].transpose(1, 0, 2)               # (B, d, K)
            sum_emb = np.sum(emb_b, axis=1)                                  # (B, K)
            sum_emb_sq = np.sum(emb_b * emb_b, axis=1)                       # (B, K)
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)     # (B,)
            scores = w0 + lin_sum + inter                                    # (B,)
            probs = 1.0 / (1.0 + np.exp(-scores))
            grad_scores = (probs - yb).astype(np.float32)                    # (B,)

            # gradients
            gw0 = np.mean(grad_scores)
            glin = np.zeros_like(lin)
            gemb = np.zeros_like(emb)

            # linear gradients: scatter-add per field
            for j in range(d):
                np.add.at(glin[j], xb[:, j], grad_scores)

            # embedding gradients: for each example, each field, grad = grad_scores * (sum_emb - emb_b)
            # we can accumulate per field-value
            for j in range(d):
                vals = xb[:, j]                     # (B,)
                # sum_emb for these examples: (B, K)
                se = sum_emb                        # (B, K)
                eb = emb_b[:, j, :]                 # (B, K)
                # grad for each example's embedding vector
                g = grad_scores[:, None] * (se - eb)    # (B, K)
                # scatter-add into gemb[j, vals, :]
                for k in range(K):
                    np.add.at(gemb[j, :, k], vals, g[:, k])

            # L2 regularization
            glin += L2 * lin
            gemb += L2 * emb

            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # lin
            m_lin = 0.9 * m_lin + 0.1 * glin
            v_lin = 0.999 * v_lin + 0.001 * glin * glin
            lin -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * gemb
            v_emb = 0.999 * v_emb + 0.001 * gemb * gemb
            emb -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x464D2031  # 'FM 1'
    out = struct.pack("<4i", magic, d, K, 1)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D2031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *lin = p + 1;
    const float *emb = lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = w0;
        for (int kk = 0; kk < K; kk++) { sum_emb[kk] = 0.0f; sum_emb_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += lin[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float ev = e[kk];
                sum_emb[kk] += ev;
                sum_emb_sq[kk] += ev * ev;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float se = sum_emb[kk];
            inter += 0.5f * (se * se - sum_emb_sq[kk]);
        }
        score += inter;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```