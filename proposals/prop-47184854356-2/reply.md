```hypothesis
Family: label-fm (factorization machine with low-rank pairwise interactions).
Reason: Adult has mixed categorical/ordinal features; FM captures interactions efficiently via embeddings, adding only O(d*k) inference cost over linear.
Failure: If interactions are negligible or embeddings overfit small data, accuracy may not surpass linear baseline.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each byte as a categorical field (256 values). Learns linear weights and k-dim embeddings per value.
Logistic loss, Adam optimizer, L2 regularization. Exports: magic, d, k, C, w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x464D0001  # 'FM' + version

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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    w0 = np.float32(0.0)
    w = (rng.normal(0, 0.01, (d, 256)) * math.sqrt(2.0 / 256)).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / 256)).astype(np.float32)

    params = [w0, w, v]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) 0/1
            B = len(idx)

            # Forward pass
            # linear part
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)
            # interaction part
            # v_selected shape (B, d, K)
            v_sel = np.stack([v[j, xb[:, j], :] for j in range(d)], axis=1)
            S = v_sel.sum(axis=1)                 # (B, K)
            Q = (v_sel ** 2).sum(axis=1)          # (B, K)
            interaction = 0.5 * ((S ** 2 - Q).sum(axis=1))  # (B,)
            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            dL_ds = p - yb  # (B,)

            # Gradients
            grad_w0 = dL_ds.sum()
            grad_w = np.zeros_like(w)
            grad_v = np.zeros_like(v)

            for j in range(d):
                np.add.at(grad_w[j], xb[:, j], dL_ds)
                # grad for v[j, val, :] = sum_i dL_ds[i] * (S[i] - v_sel[i, j, :])
                gv = dL_ds[:, None] * (S - v_sel[:, j, :])  # (B, K)
                np.add.at(grad_v[j], xb[:, j], gv)

            # L2 regularization
            grad_w += L2 * w
            grad_v += L2 * v

            grads = [np.float32(grad_w0), grad_w.astype(np.float32), grad_v.astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v_adam *= BETA2; v_adam += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v_adam / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    # header: magic, d, K, C
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *Q = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < K; kk++) { S[kk] = 0.0f; Q[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vjk = vj[kk];
                S[kk] += vjk;
                Q[kk] += vjk * vjk;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) interaction += S[kk] * S[kk] - Q[kk];
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```