```hypothesis
Family: label-fm (Factorization Machine on raw 256-category features).
Why: The Adult task has 14 features already binned into 256 values each. A rank-8 FM captures pairwise feature interactions with only ~32k parameters, fitting in cache and evaluating in O(d·k) ≈ 112 FLOPs/item. This should surpass the linear model's 0.8524 accuracy while staying far cheaper than gbdt/mlp (target < 1000 Ir/item). If dev accuracy ≤ 0.8524 or Ir/item > 1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3132, d, k; float32 bias; float32 W[d*256]; float32 V[d*256*k]."""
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias, W[d,256], V[d,256,K]
    bias = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            linear = bias + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            s_vec = np.zeros((B, K), dtype=np.float32)
            s2_vec = np.zeros((B, K), dtype=np.float32)
            for f in range(d):
                vf = V[f, xb[:, f]]          # (B, K)
                s_vec += vf
                s2_vec += vf * vf
            inter = 0.5 * np.sum(s_vec * s_vec - s2_vec, axis=1)
            logit = linear + inter

            # Binary cross-entropy gradient wrt logit
            # dL/dlogit = sigmoid(logit) - y
            sig = 1.0 / (1.0 + np.exp(-logit))
            dlogit = (sig - yb).astype(np.float32)   # (B,)

            # Gradients
            g_bias = np.sum(dlogit)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            for f in range(d):
                vals = xb[:, f]
                # gW[f, val] += sum_{i: x_i,f=val} dlogit_i
                np.add.at(gW[f], vals, dlogit)
                # gV[f, val, l] += sum_{i: x_i,f=val} dlogit_i * (s_vec[i,l] - V[f,val,l])
                for l in range(K):
                    diff = dlogit * (s_vec[:, l] - V[f, vals, l])
                    np.add.at(gV[f, :, l], vals, diff)

            # L2 regularization
            gW += L2 * W
            gV += L2 * V

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_bias_hat = m_bias / (1 - 0.9 ** t)
            v_bias_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + 1e-8)

            # W
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)

            # V
            mV = 0.9 * mV + 0.1 * gV
            vV = 0.999 * vV + 0.001 * gV * gV
            mV_hat = mV / (1 - 0.9 ** t)
            vV_hat = vV / (1 - 0.999 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + 1e-8)

    # Serialize
    magic = 0x464D3132  # FM12
    out = struct.pack("<3i", magic, d, K)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0..255). Output: one byte class (0/1). */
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
    if (nw < 12 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d <= 0 || d > 256 || K <= 0 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 3);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = (float *)malloc(sizeof(float) * K);
    float *s2 = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias;
        for (int l = 0; l < K; l++) { s[l] = 0.0f; s2[l] = 0.0f; }
        for (int f = 0; f < d; f++) {
            int val = xi[f];
            score += W[(long)f * 256 + val];
            const float *vf = V + ((long)f * 256 + val) * K;
            for (int l = 0; l < K; l++) {
                float v = vf[l];
                s[l] += v;
                s2[l] += v * v;
            }
        }
        for (int l = 0; l < K; l++) score += 0.5f * (s[l] * s[l] - s2[l]);
        unsigned char cls = (score >= 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```