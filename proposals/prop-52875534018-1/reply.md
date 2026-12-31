```hypothesis
Family: label-cnn1d (1D CNN with two conv layers + global pooling). The anomaly patterns (spikes, level shifts, frequency changes) are local temporal motifs that convolutions detect efficiently. Per-position z-scoring preserves phase-dependent variance of the sinusoid. Two layers (8 filters, kernels 5 and 3) give receptive field 7, enough to capture spike width and half-cycle frequency cues. Global average pooling yields translation-invariant features for the final linear classifier. Expected to beat label-linear (0.9695) by modeling temporal structure; if dev accuracy < 0.975, the architecture is insufficient.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
Architecture: input(64) -> norm -> Conv1(8 filters, k=5, pad=2) -> ReLU
-> Conv2(8 filters, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Dense(2).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic seed=1, single thread, numpy only.
Weights format (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, F1=8, K1=5, F2=8, K2=3, C=2
  mean[d], std[d] (float32)
  W1[F1][K1], b1[F1]
  W2[F2][F1][K2], b2[F2]
  W3[C][F2], b3[C]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F1, K1, F2, K2 = 8, 5, 8, 3
PAD1, PAD2 = K1 // 2, K2 // 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def relu(x):
    return np.maximum(x, 0)


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_grad(probs, y):
    """dL/dlogits for cross entropy, shape (B, C)"""
    g = probs.copy()
    g[np.arange(len(y)), y] -= 1.0
    return g / len(y)


def conv1d_forward(x, W, b, pad):
    """x: (B, T, Cin), W: (Cout, Cin, K), b: (Cout,) -> (B, T, Cout)"""
    B, T, Cin = x.shape
    Cout, _, K = W.shape
    out = np.zeros((B, T, Cout), dtype=np.float32)
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    for t in range(T):
        window = x_pad[:, t:t+K, :]  # (B, K, Cin)
        # (B, K, Cin) @ (Cout, Cin, K)^T -> (B, Cout)
        out[:, t] = np.einsum('bkc,ock->bo', window, W) + b
    return out


def conv1d_backward(x, grad_out, W, pad):
    """x: (B, T, Cin), grad_out: (B, T, Cout), W: (Cout, Cin, K)
    Returns: grad_x (B, T, Cin), grad_W (Cout, Cin, K), grad_b (Cout,)"""
    B, T, Cin = x.shape
    Cout, _, K = W.shape
    grad_x = np.zeros_like(x)
    grad_W = np.zeros_like(W)
    grad_b = grad_out.sum(axis=(0, 1))
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    grad_x_pad = np.zeros_like(x_pad)
    for t in range(T):
        window = x_pad[:, t:t+K, :]  # (B, K, Cin)
        g = grad_out[:, t, :]        # (B, Cout)
        # grad_W: (Cout, Cin, K) += sum_b (g_b[:, None, None] * window_b[None, :, :].transpose?)
        # g: (B, Cout), window: (B, K, Cin) -> grad_W: (Cout, Cin, K)
        grad_W += np.einsum('bo,bkc->ock', g, window)
        # grad_x_pad: (B, K, Cin) += g @ W
        grad_x_pad[:, t:t+K, :] += np.einsum('bo,ock->bkc', g, W)
    grad_x = grad_x_pad[:, pad:pad+T, :]
    return grad_x, grad_W, grad_b


def dense_forward(x, W, b):
    """x: (B, D), W: (C, D), b: (C,) -> (B, C)"""
    return x @ W.T + b


def dense_backward(x, grad_out, W):
    """x: (B, D), grad_out: (B, C), W: (C, D)
    Returns: grad_x (B, D), grad_W (C, D), grad_b (C,)"""
    grad_x = grad_out @ W
    grad_W = grad_out.T @ x
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_W, grad_b


def global_avg_pool_forward(x):
    """x: (B, T, C) -> (B, C)"""
    return x.mean(axis=1)


def global_avg_pool_backward(grad_out, T):
    """grad_out: (B, C) -> (B, T, C)"""
    B, C = grad_out.shape
    return np.broadcast_to(grad_out[:, None, :] / T, (B, T, C))


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std)[:, :, None]  # (n, 64, 1)

    # Initialize weights
    # Conv1: (F1, 1, K1)
    W1 = (rng.uniform(-1, 1, (F1, 1, K1)) * math.sqrt(6.0 / K1)).astype(np.float32)
    b1 = np.zeros(F1, np.float32)
    # Conv2: (F2, F1, K2)
    W2 = (rng.uniform(-1, 1, (F2, F1, K2)) * math.sqrt(6.0 / (F1 * K2))).astype(np.float32)
    b2 = np.zeros(F2, np.float32)
    # Dense: (C, F2)
    W3 = (rng.uniform(-1, 1, (C, F2)) * math.sqrt(6.0 / F2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(idx)

            # Forward
            c1 = conv1d_forward(x, W1, b1, PAD1)
            h1 = relu(c1)
            c2 = conv1d_forward(h1, W2, b2, PAD2)
            h2 = relu(c2)
            pool = global_avg_pool_forward(h2)
            logits = dense_forward(pool, W3, b3)
            probs = softmax(logits)

            # Loss gradient
            g = cross_entropy_grad(probs, yy)  # (B, C)

            # Backward
            g_pool, gW3, gb3 = dense_backward(pool, g, W3)
            g_h2 = global_avg_pool_backward(g_pool, 64)
            g_c2 = g_h2 * (h2 > 0)
            g_h1, gW2, gb2 = conv1d_backward(h1, g_c2, W2, PAD2)
            g_c1 = g_h1 * (h1 > 0)
            _, gW1, gb1 = conv1d_backward(x, g_c1, W1, PAD1)

            # L2 regularization gradients
            gW1 += L2 * W1
            gW2 += L2 * W2
            gW3 += L2 * W3

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, F1, K1, F2, K2, C (7 int32)
    header = struct.pack("<7i", 0x434E4E31, d, F1, K1, F2, K2, C)
    # Floats in order: mean[d], std[d], W1[F1][K1], b1[F1], W2[F2][F1][K2], b2[F2], W3[C][F2], b3[C]
    # Note: W1 is (F1, 1, K1) -> flatten as (F1, K1) skipping Cin=1
    W1_flat = W1[:, 0, :]  # (F1, K1)
    # W2 is (F2, F1, K2)
    # W3 is (C, F2)
    body = (
        mean.tobytes() + std.tobytes() +
        W1_flat.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with two conv layers + global avg pool + dense.
 * Weights format (little-endian):
 *   magic=0x434E4E31, d, F1, K1, F2, K2, C
 *   mean[d], std[d]
 *   W1[F1][K1], b1[F1]
 *   W2[F2][F1][K2], b2[F2]
 *   W3[C][F2], b3[C] */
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

#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define MIN(a,b) ((a) < (b) ? (a) : (b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F1 = hd[2], K1 = hd[3], F2 = hd[4], K2 = hd[5], C = hd[6];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD1 = K1 / 2, PAD2 = K2 / 2;

    /* Expected float count:
     * mean[d] + std[d] + W1[F1*K1] + b1[F1] + W2[F2*F1*K2] + b2[F2] + W3[C*F2] + b3[C] */
    long exp_floats = 2L*d + (long)F1*K1 + F1 + (long)F2*F1*K2 + F2 + (long)C*F2 + C;
    long exp_bytes = 28 + 4L * exp_floats;
    if (nw != exp_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, exp_bytes); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *W1 = p; p += (long)F1 * K1;
    const float *b1 = p; p += F1;
    const float *W2 = p; p += (long)F2 * F1 * K2;
    const float *b2 = p; p += F2;
    const float *W3 = p; p += (long)C * F2;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Buffers: input norm (64), conv1 out (64*F1), conv2 out (64*F2), pool (F2), logits (C) */
    float *in_norm = malloc(sizeof(float) * d);
    float *c1 = malloc(sizeof(float) * d * F1);
    float *c2 = malloc(sizeof(float) * d * F2);
    float *pool = malloc(sizeof(float) * F2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize input */
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        /* Conv1: (F1, 1, K1) -> output (d, F1) */
        for (int f = 0; f < F1; f++) {
            const float *w = W1 + (long)f * K1;
            float bias = b1[f];
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K1; kk++) {
                    int idx = t - PAD1 + kk;
                    if (idx >= 0 && idx < d) {
                        acc += in_norm[idx] * w[kk];
                    }
                }
                c1[(long)t * F1 + f] = acc > 0 ? acc : 0;  // ReLU
            }
        }

        /* Conv2: (F2, F1, K2) -> output (d, F2) */
        for (int f2 = 0; f2 < F2; f2++) {
            float bias = b2[f2];
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K2; kk++) {
                    int idx = t - PAD2 + kk;
                    if (idx >= 0 && idx < d) {
                        const float *w = W2 + ((long)f2 * F1 + 0) * K2 + kk;
                        for (int f1 = 0; f1 < F1; f1++) {
                            acc += c1[(long)idx * F1 + f1] * w[f1 * K2];
                        }
                    }
                }
                c2[(long)t * F2 + f2] = acc > 0 ? acc : 0;  // ReLU
            }
        }

        /* Global average pool */
        for (int f2 = 0; f2 < F2; f2++) {
            float sum = 0;
            for (int t = 0; t < d; t++) {
                sum += c2[(long)t * F2 + f2];
            }
            pool[f2] = sum / d;
        }

        /* Dense: (C, F2) */
        for (int c = 0; c < C; c++) {
            float acc = b3[c];
            const float *w = W3 + (long)c * F2;
            for (int f2 = 0; f2 < F2; f2++) {
                acc += pool[f2] * w[f2];
            }
            logits[c] = acc;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```