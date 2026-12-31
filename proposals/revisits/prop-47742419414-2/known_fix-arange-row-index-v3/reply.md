```hypothesis
Family: label-fm (factorization machine with rank-4 embeddings).
Why: Adult has mixed ordinal/categorical features; a linear model misses pairwise interactions. A factorization machine captures all pairwise interactions via low-rank embeddings, adding only ~18k parameters (d=14, 256 values, k=4). Training with Adam on the full dataset is fast and deterministic. Inference computes the interaction term in O(d*k) time, staying close to linear cost.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or CPU cost > 2× label-linear.
```

```python
"""Factorization Machine (rank k) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C; float32 w0, w[d*256], V[d*256*k]."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = xb.shape[0]

            # linear term: w0 + sum_j w[j, xb[:,j]]
            lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (bsz,)

            # interaction term: 0.5 * sum_f ( (sum_j V[j, xb_j, f])^2 - sum_j V[j, xb_j, f]^2 )
            # V[xb] shape (bsz, d, K)
            V_x = V[np.arange(d), xb.T].transpose(1, 0, 2)  # (bsz, d, K)
            sum_V = V_x.sum(axis=1)                         # (bsz, K)
            sum_V2 = (V_x * V_x).sum(axis=1)                # (bsz, K)
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))  # (bsz,)

            score = lin + inter
            p = sigmoid(score)
            grad = (p - yb).astype(np.float32)  # (bsz,)

            # gradients
            g_w0 = grad.mean()
            # w gradient: for each feature j, value v, add grad_i where xb_i,j == v
            g_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)
            g_w /= bsz
            g_w += L2 * w

            # V gradient: for each feature j, value v, factor f:
            # d inter / d V_jvf = (sum_V_f - V_jvf) * grad_i
            g_V = np.zeros_like(V)
            for j in range(d):
                V_x_j = V_x[:, j, :]  # (bsz, K)
                # (sum_V - V_x_j) shape (bsz, K)
                diff = sum_V - V_x_j
                # multiply by grad[:, None]
                g_V_j = (diff * grad[:, None]).T @ np.eye(256, dtype=np.float32)[xb[:, j]]  # (K, 256) -> need (256, K)
                # Actually easier: loop over batch
                for i in range(bsz):
                    v = xb[i, j]
                    g_V[j, v] += diff[i] * grad[i]
            g_V /= bsz
            g_V += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index (0 or 1). */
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
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wb + 16);
    float w0 = *ptr++;                          // w0
    const float *w = ptr; ptr += d * 256;       // w[d][256]
    const float *V = ptr;                       // V[d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[4], sum_V2[4];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear term
        float score = w0;
        for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];

        // interaction term
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + (j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_V[f] += vf;
                sum_V2[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) score += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);

        // binary classification
        unsigned char pred = (1.0f / (1.0f + expf(-score)) > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```