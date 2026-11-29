```hypothesis
We propose a Factorization Machine family "label-fm" that adds low-rank pairwise interactions to a linear model. The adult dataset has many categorical features where interactions (e.g., education × occupation) are known to be predictive. A rank-4 FM adds only ~14×256×4 ≈ 14k parameters, keeping inference fast (O(d×K) per item). It should beat label-linear (0.8524) by capturing interactions, while being cheaper than label-mlp16 (2325 Ir/item). If it does not exceed 0.855 on dev, the interaction benefit is negligible.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Model: linear weights per (feature,value,class) + embeddings per (feature,value,factor)
for a rank-K FM interaction added to class 1 logit. K=4, Adam lr=0.01, L2=1e-4,
batch=256, epochs=20. Exported as per-feature lookup tables.
Format: int32 magic 0x464D4C31, d, K, C; float32 W_lin[d][256][C], E[d][256][K], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    W_lin = np.zeros((d, 256, C), dtype=np.float32)
    E = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [W_lin, E, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            bsz = len(yy)

            # Forward
            logits = np.zeros((bsz, C), dtype=np.float32)
            for c in range(C):
                logits[:, c] = b[c]
            for j in range(d):
                logits += W_lin[j, x[:, j], :]
            if K > 0:
                sum_e = np.zeros((bsz, K), dtype=np.float32)
                sum_e_sq = np.zeros((bsz, K), dtype=np.float32)
                for j in range(d):
                    e_j = E[j, x[:, j], :]
                    sum_e += e_j
                    sum_e_sq += e_j * e_j
                interaction = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)
                logits[:, 1] += interaction

            # Softmax cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bsz), yy] -= 1.0
            dlogits /= bsz

            # Backprop
            db = np.sum(dlogits, axis=0)
            dW_lin = np.zeros_like(W_lin)
            for j in range(d):
                for i in range(bsz):
                    v = x[i, j]
                    dW_lin[j, v, :] += dlogits[i, :]
            dE = np.zeros_like(E)
            if K > 0:
                for i in range(bsz):
                    for j in range(d):
                        v = x[i, j]
                        e_j = E[j, v, :]
                        dE[j, v, :] += dlogits[i, 1] * (sum_e[i, :] - e_j)

            dW_lin += L2 * W_lin
            dE += L2 * E
            grads = [dW_lin, dE, db]

            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank-K) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x464D4C31, d, K, C; float32 W_lin[d][256][C], E[d][256][K], b[C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14 || K < 0 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * C + (long)d * 256 * K + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *E = W_lin + (long)d * 256 * C;
    const float *b = E + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        if (K > 0) {
            float sum_e[16] = {0}, sum_e_sq[16] = {0};
            for (int j = 0; j < d; j++) {
                const float *e = E + ((long)j * 256 + xi[j]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_e[kk] += val;
                    sum_e_sq[kk] += val * val;
                }
            }
            float interaction = 0.0f;
            for (int kk = 0; kk < K; kk++) interaction += sum_e[kk] * sum_e[kk] - sum_e_sq[kk];
            scores[1] += 0.5f * interaction;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```