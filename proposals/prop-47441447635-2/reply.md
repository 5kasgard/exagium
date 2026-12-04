```hypothesis
Factorization Machine (label-fm) with k=8 factors captures pairwise feature interactions (e.g., education×occupation, marital-status×relationship) crucial for Adult, while the raw 14-byte input (256 values/feature) maps perfectly to FM's field-aware structure. Training uses Adam on logistic loss with L2; inference is O(d·k) = 112 FMA ops/item. Expects ~0.858 dev accuracy (near label-mlp16's 0.8591) at ~1000 Ir/item (below label-mlp16's 2325). If dev accuracy ≤0.853, interactions aren't helping enough vs linear.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each of d=14 bytes (0-255) as a field; learns per-value bias w[j][v] and k-dim embedding V[j][v][f].
Score = w0 + sum_j w[j][x_j] + 0.5*sum_f((sum_j V[j][x_j][f])^2 - sum_j V[j][x_j][f]^2).
Binary logistic loss, Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(300000/n)).
Exports: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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

    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward
            scores = np.full(b, w0, dtype=np.float32)
            # Linear part
            for j in range(d):
                scores += w[j, xb[:, j]]
            # Factorization part
            sum_f = np.zeros((b, K), dtype=np.float32)
            sum_sq_f = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j], :]      # (b, K)
                sum_f += vj
                sum_sq_f += vj * vj
            scores += 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-scores))
            grad = p - yb.astype(np.float32)    # (b,)

            # Gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                for v in range(256):
                    mask = (xj == v)
                    if not mask.any():
                        continue
                    gm = grad[mask]
                    g_w[j, v] = gm.mean() + L2 * w[j, v]
                    # V grad: mean(grad * (sum_f - V[j,v,:]))
                    sf = sum_f[mask, :]         # (m, K)
                    vjv = V[j, v, :]            # (K,)
                    g_V[j, v, :] = (gm[:, None] * (sf - vjv)).mean(axis=0) + L2 * vjv

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Pack weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record (0-255 each). Output: one byte class index (0 or 1).
 * Weights format: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += w[(long)j * 256 + v];
            const float *vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = vjv[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```