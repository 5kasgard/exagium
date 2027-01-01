```hypothesis
We propose a lightweight 1D CNN family (cnn1d) for this anomaly task. The model uses per-position z-scoring, a single convolutional layer (16 filters, kernel 5, ReLU), global max pooling, and a linear classifier. This captures local spike/frequency-shift patterns better than linear models while staying fast. If dev accuracy does not exceed label-linear by ≥0.5% absolute, the family is not worthwhile.
```

```python
"""1D CNN family for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
F = 16          # number of filters
K = 5           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
SEED = 1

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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (N, d)

    # Initialize weights
    # conv: (F, K)
    scale = math.sqrt(2.0 / K)
    conv_w = (rng.normal(0, scale, (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: (F, C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    N = Xn.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # conv with zero padding (same)
            # We'll compute manually for gradient simplicity
            # Use im2col
            patches = np.zeros((B, d, F, K), np.float32)
            for i in range(d):
                for k in range(K):
                    pos = i - K//2 + k
                    if 0 <= pos < d:
                        patches[:, i, :, k] = x[:, pos, None]
            # conv out: (B, d, F)
            conv_out = np.einsum('bdik,fk->bdf', patches, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # global max pooling over d
            pooled = relu_out.max(axis=1)   # (B, F)
            logits = pooled @ lin_w + lin_b  # (B, C)

            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # Backward
            grad_lin_w = pooled.T @ probs + L2 * lin_w
            grad_lin_b = probs.sum(axis=0)
            grad_pooled = probs @ lin_w.T   # (B, F)

            # ReLU mask
            grad_relu = grad_pooled[:, None, :] * (relu_out > 0)  # (B, d, F)

            # conv gradients
            grad_conv_w = np.einsum('bdik,bdf->fk', patches, grad_relu) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # header: magic, d, F, K, C (5 uint32)
    header = struct.pack("<5I", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label tasks: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 4 * 2          /* mean, std */
        + (size_t)F * K * 4          /* conv_w */
        + (size_t)F * 4              /* conv_b */
        + (size_t)F * C * 4          /* lin_w */
        + (size_t)C * 4;             /* lin_b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *lin_w  = ptr; ptr += F * C;
    const float *lin_b  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *relu_out = (float *)malloc(d * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        /* conv with zero padding (same) */
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = j - K/2 + kk;
                    if (pos_in >= 0 && pos_in < d) {
                        sum += xn[pos_in] * conv_w[f * K + kk];
                    }
                }
                conv_out[j * F + f] = sum;
            }
        }

        /* ReLU + global max pooling */
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > 0) {
                    relu_out[j * F + f] = v;
                    if (v > maxv) maxv = v;
                } else {
                    relu_out[j * F + f] = 0;
                }
            }
            pooled[f] = maxv;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(relu_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```