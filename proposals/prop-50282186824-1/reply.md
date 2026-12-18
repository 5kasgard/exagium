```hypothesis
A 1D CNN with 8 filters of kernel size 5 and global average pooling captures local temporal anomalies (spikes, level shifts, frequency changes) better than a linear model. The model has ~194 float32 parameters (≈0.8 KB) and inference costs ~64*5*8 ≈ 2560 FLOPs/item. If dev accuracy does not exceed label-linear by ≥1%, the family fails.
```

```python
"""1D CNN family for fixed-size byte label tasks: one conv layer + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x434E4E31, d, K, ksz, C; float32 mean[d], std[d], conv_W[K,ksz], conv_b[K], lin_W[K,C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, KSZ = 8, 5          # filters, kernel size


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score normalization
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # parameters
    conv_W = (rng.normal(0, math.sqrt(2.0 / KSZ), (K, KSZ))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_W  = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pool_len = d - KSZ + 1

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                     # (b, d)
            yy = y[idx]

            # forward
            # conv: (b, pool_len, K)
            conv_out = np.zeros((len(idx), pool_len, K), np.float32)
            for k in range(K):
                for p in range(pool_len):
                    conv_out[:, p, k] = np.dot(x[:, p:p+KSZ], conv_W[k]) + conv_b[k]
            relu = np.maximum(conv_out, 0)
            pooled = relu.mean(axis=1)                  # (b, K)
            scores = pooled @ lin_W + lin_b               # (b, C)

            # softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)   # (b, C)

            # backward
            grad_lin_W = pooled.T @ grad_scores + L2 * lin_W
            grad_lin_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ lin_W.T                # (b, K)
            grad_relu = grad_pooled[:, None, :] / pool_len     # (b, 1, K)
            grad_relu[relu == 0] = 0

            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                for p in range(pool_len):
                    grad_conv_W[k] += np.dot(x[:, p:p+KSZ].T, grad_relu[:, 0, k])
                grad_conv_b[k] = grad_relu[:, 0, k].sum()
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, K, KSZ, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_W.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], KSZ = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || KSZ <= 0 || KSZ > d) { fprintf(stderr, "bad header\n"); return 3; }
    int pool_len = d - KSZ + 1;
    size_t expected = 20 + 4L * (2L*d + (long)K*KSZ + K + (long)K*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * KSZ;
    const float *lin_W  = conv_b + K;
    const float *lin_b  = lin_W  + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < K; f++) pooled[f] = 0.0f;
        for (int f = 0; f < K; f++) {
            const float *w = conv_W + (long)f * KSZ;
            for (int p = 0; p < pool_len; p++) {
                float acc = conv_b[f];
                for (int o = 0; o < KSZ; o++) acc += xn[p+o] * w[o];
                if (acc > 0) pooled[f] += acc;
            }
            pooled[f] /= pool_len;
        }

        for (int c = 0; c < C; c++) scores[c] = lin_b[c];
        for (int f = 0; f < K; f++) {
            const float *w = lin_W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += pooled[f] * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```