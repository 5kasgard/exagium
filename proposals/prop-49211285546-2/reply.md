```hypothesis
We propose a Factorization Machine (FM) family that models all pairwise feature interactions via low-rank embeddings (k=4). Adult's 14 features (each 256 bins) yield 91 interactions; an FM captures these with only ~18k parameters. It should beat label-linear (0.8524) by modeling interactions, while being faster and smaller than label-gbdt. If dev accuracy does not exceed 0.8524, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D0001, d, k, C; float32 bias, w[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-5, 64, 20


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
    # Parameters: bias, w[d,256], emb[d,256,K]
    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 1.0 / math.sqrt(K), size=(d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward: compute scores
            # bias
            scores = np.full(B, bias, dtype=np.float32)
            # linear term
            for j in range(d):
                scores += w[j, xb[:, j]]
            # pairwise interactions
            for i in range(d):
                ei = emb[i, xb[:, i], :]   # (B, K)
                for j in range(i + 1, d):
                    ej = emb[j, xb[:, j], :]
                    scores += np.sum(ei * ej, axis=1)

            # Logistic loss gradient
            p = sigmoid(scores)                 # (B,)
            grad = (p - yb).astype(np.float32)  # dL/dscore

            # Backward
            # bias
            g_bias = grad.mean()
            # linear weights
            g_w = np.zeros_like(w)
            for j in range(d):
                # accumulate gradient for each value
                np.add.at(g_w[j], xb[:, j], grad)
            g_w /= B
            # embeddings
            g_emb = np.zeros_like(emb)
            for i in range(d):
                ei = emb[i, xb[:, i], :]   # (B, K)
                for j in range(i + 1, d):
                    ej = emb[j, xb[:, j], :]
                    # grad wrt ei = grad[:,None] * ej
                    # grad wrt ej = grad[:,None] * ei
                    g_ei = grad[:, None] * ej
                    g_ej = grad[:, None] * ei
                    np.add.at(g_emb[i], xb[:, i], g_ei)
                    np.add.at(g_emb[j], xb[:, j], g_ej)
            g_emb /= B

            # L2 regularization
            g_w += L2 * w
            g_emb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # Write weights.bin
    magic = 0x464D0001  # 'FM' + version
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *emb = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        // linear term
        for (int j = 0; j < d; j++) score += w[(long)j * 256 + xi[j]];
        // pairwise interactions
        for (int i1 = 0; i1 < d; i1++) {
            const float *e1 = emb + ((long)i1 * 256 + xi[i1]) * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *e2 = emb + ((long)i2 * 256 + xi[i2]) * K;
                // unrolled dot for K=4
                score += e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2] + e1[3] * e2[3];
            }
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```