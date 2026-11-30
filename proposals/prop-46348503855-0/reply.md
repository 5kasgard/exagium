```hypothesis
Family: label-fm (Factorization Machine with embedding dimension 4).
Why: Adult has strong pairwise feature interactions (education×occupation, marital-status×relationship, etc.).
FM captures all pairwise interactions in O(d·k) time/space (d=14, k=4) and adds only ~18k parameters.
It should beat label-linear (0.8524) while staying well below label-mlp16 cost (2325 Ir/item).
Failure: dev accuracy ≤ 0.8524 or inference cost > 2× label-linear.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D3130, d, k, C; float32 linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4                 # embedding dimension
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # parameters
    lin = np.zeros((d, 256), np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, K))).astype(np.float32)
    params = [lin, emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_term = np.sum(lin[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            emb_vals = emb[np.arange(d)[:, None], xb.T]  # (d, bsz, K)
            sum_emb = emb_vals.sum(axis=0)               # (bsz, K)
            sum_emb_sq = (emb_vals ** 2).sum(axis=0)     # (bsz, K)
            inter = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)  # (bsz,)
            logits = lin_term + inter

            # BCE gradient: dL/dlogit = sigmoid(logit) - y
            sig = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (sig - yb).astype(np.float32)  # (bsz,)

            # gradients
            g_lin = np.zeros_like(lin)
            g_emb = np.zeros_like(emb)

            # linear gradient: add grad_logit to each feature's value
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad_logit)

            # embedding gradient: for each feature j, grad = grad_logit * (sum_emb - v_j)
            # sum_emb shape (bsz, K), emb_vals[j] shape (bsz, K)
            for j in range(d):
                vj = emb_vals[j]                     # (bsz, K)
                factor = grad_logit[:, None] * (sum_emb - vj)  # (bsz, K)
                np.add.at(g_emb[j], xb[:, j], factor)

            # L2 regularization
            g_lin += L2 * lin
            g_emb += L2 * emb

            grads = [g_lin, g_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, K, C)
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (0 or 1).
 * Weights format: magic(0x464D3130), d, k, C; float32 linear[d][256], embed[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + (size_t)d * 256 * (1 + K) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(K * sizeof(float));
    float *sum_emb_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = 0.0f;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            logit += lin[(size_t)j * 256 + val];
            const float *v = emb + ((size_t)j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_emb[f] += vf;
                sum_emb_sq[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```