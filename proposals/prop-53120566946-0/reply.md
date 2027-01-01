```hypothesis
Family: label-simplecnn. A tiny 1D CNN (one conv layer + global average pooling + linear) learns shift-invariant spike/shift/frequency detectors that a per-byte linear model cannot. The 64-sample windows are short enough that a single conv layer with 32 filters of width 5 captures local anomaly patterns; global pooling gives fixed-size representation for the linear head. Expected to beat label-linear (0.9695) on dev accuracy with similar CPU cost (~10k instructions/item). Failure sign: dev accuracy ≤ 0.970.
```

```python
"""label-simplecnn: 1D CNN for fixed-byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,1) -> norm per position -> conv1d(32 filters, k=5, pad=2) -> ReLU -> global avg pool -> linear(2) -> softmax.
Exported weights: magic 0x434E4E31, d=64, C=2, F=32, K=5; float32 mean[64], std[64], W[F,1,K], b[F], W2[F,C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
F, K = 32, 5  # filters, kernel size
PAD = K // 2
C = 2
D = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):  # x: (N, D, 1), W: (F, 1, K), b: (F,) -> (N, D, F)
    N, D, _ = x.shape
    out = np.zeros((N, D, F), np.float32)
    for f in range(F):
        w = W[f, 0]
        for n in range(N):
            for d in range(D):
                s = b[f]
                for k in range(K):
                    idx = d - PAD + k
                    if 0 <= idx < D:
                        s += x[n, idx, 0] * w[k]
                out[n, d, f] = s
    return out

def conv1d_backward(grad_out, x, W):  # grad_out: (N, D, F), x: (N, D, 1), W: (F, 1, K)
    N, D, _ = x.shape
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, np.float32)
    grad_x = np.zeros_like(x)
    for f in range(F):
        for n in range(N):
            for d in range(D):
                g = grad_out[n, d, f]
                grad_b[f] += g
                for k in range(K):
                    idx = d - PAD + k
                    if 0 <= idx < D:
                        grad_W[f, 0, k] += g * x[n, idx, 0]
                        grad_x[n, idx, 0] += g * W[f, 0, k]
    return grad_x, grad_W, grad_b

def relu_forward(x):
    return np.maximum(x, 0)

def relu_backward(grad_out, x):
    return grad_out * (x > 0)

def gap_forward(x):  # (N, D, F) -> (N, F)
    return x.mean(axis=1)

def gap_backward(grad_out, x):  # grad_out: (N, F), x: (N, D, F)
    N, D, F = x.shape
    grad_x = np.zeros_like(x)
    for n in range(N):
        for f in range(F):
            grad_x[n, :, f] = grad_out[n, f] / D
    return grad_x

def linear_forward(x, W, b):  # x: (N, F), W: (F, C), b: (C,) -> (N, C)
    return x @ W + b

def linear_backward(grad_out, x, W):  # grad_out: (N, C), x: (N, F), W: (F, C)
    grad_W = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ W.T
    return grad_x, grad_W, grad_b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)[..., None]  # (N, D, 1)

    rng = np.random.default_rng(SEED)
    # He init for conv
    W1 = (rng.normal(0, math.sqrt(2.0 / K), (F, 1, K))).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    # Xavier for linear
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / (F + C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Adam state
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]

            # forward
            c1 = conv1d_forward(x, W1, b1)
            r1 = relu_forward(c1)
            gp = gap_forward(r1)
            logits = linear_forward(gp, W2, b2)
            loss, grad = softmax_cross_entropy(logits, yy)

            # backward
            grad_gp, grad_W2, grad_b2 = linear_backward(grad, gp, W2)
            grad_r1 = gap_backward(grad_gp, r1)
            grad_c1 = relu_backward(grad_r1, c1)
            grad_x, grad_W1, grad_b1 = conv1d_backward(grad_c1, x, W1)

            # L2
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, D, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-simplecnn infer: ./infer weights.bin in.rec N
 * 1D conv (32 filters, k=5, pad=2) -> ReLU -> global avg pool -> linear(2) -> argmax.
 * Weights format: magic 0x434E4E31, d=64, C=2, F=32, K=5; float32 mean[64], std[64], W[F,1,K], b[F], W2[F,C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 32 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F * K + F + F * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W1   = std + d;           // [F][K]
    const float *b1   = W1 + (size_t)F * K;
    const float *W2   = b1 + F;            // [F][C]
    const float *b2   = W2 + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *gap = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d: 32 filters, kernel 5, pad 2 -> output [64][32]
        for (int f = 0; f < F; f++) {
            const float *w = W1 + (size_t)f * K;
            float bias = b1[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - 2 + kk;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                conv_out[(size_t)j * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global average pool over 64 positions
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[(size_t)j * F + f];
            gap[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += gap[f] * W2[(size_t)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```