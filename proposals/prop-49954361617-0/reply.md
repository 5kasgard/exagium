```hypothesis
Family: label-conv1d (1D convolution + global pooling + tiny MLP).
Why: Anomalies (spikes, level shifts, frequency changes) create distinctive local patterns in the 64-sample sinusoid windows that a linear model on raw bytes cannot capture efficiently. A small 1D conv (16 filters, kernel=5) with ReLU and global max+avg pooling extracts translation-invariant local features (edges, curvature, oscillations) at very low cost (~5K MACs/item), then a 16-unit hidden layer classifies. This should beat label-linear accuracy while keeping weights ~2.6 KB and inference fast.
Failure signal: If dev accuracy <= label-linear (once baseline is measured) or instructions/item exceeds ~2x label-linear.
```

```python
"""label-conv1d: 1D conv (16 filters, kernel=5) + ReLU + global max/avg pool + MLP(16->2).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy+stdlib only. Exports compact float32 weights."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F, K, H, C = 16, 5, 16, 2          # filters, kernel, hidden, classes
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = K // 2                       # same padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k):                  # x: (n, d) -> (n, d, k)
    n, d = x.shape
    xp = np.pad(x, ((0, 0), (PAD, PAD)), mode='edge')
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (n, d, k)
    return cols.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and C == card["classes"]

    # Normalize input to [-1, 1] for training stability
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X_col = im2col(X, K)                       # (n, d, K)

    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K), bias: (F,)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # MLP: fc1 (2F -> H), fc2 (H -> C)
    W1 = (rng.uniform(-1, 1, (2*F, H)) * math.sqrt(6.0 / (2*F))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = X_col[idx]                 # (b, d, K)
            yy = y[idx]
            b = len(yy)

            # Forward conv: (b, d, K) @ (F, K)^T -> (b, d, F)
            conv_out = np.einsum('bdk,fk->bdf', x_col, W_conv) + b_conv  # (b, d, F)
            relu_out = np.maximum(conv_out, 0)

            # Global max + avg pool: (b, d, F) -> (b, 2F)
            pool_max = relu_out.max(axis=1)
            pool_avg = relu_out.mean(axis=1)
            feat = np.concatenate([pool_max, pool_avg], axis=1)         # (b, 2F)

            # MLP forward
            h = feat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Loss gradient
            g = softmax_grad(logits, yy)                    # (b, C)

            # Backprop MLP
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(axis=0)
            g_h_relu = g @ W2.T
            g_h = g_h_relu * (h > 0)
            g_W1 = feat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_feat = g_h @ W1.T                              # (b, 2F)

            # Backprop pooling
            g_pool_max = g_feat[:, :F]                       # (b, F)
            g_pool_avg = g_feat[:, F:]                       # (b, F)
            g_relu = np.zeros_like(relu_out)                 # (b, d, F)
            # max pool gradient: route to argmax positions
            argmax = relu_out.argmax(axis=1)                 # (b, F)
            for f in range(F):
                g_relu[np.arange(b), argmax[:, f], f] += g_pool_max[:, f]
            # avg pool gradient: distribute evenly
            g_relu += g_pool_avg[:, None, :] / d

            # Backprop ReLU
            g_conv = g_relu * (conv_out > 0)

            # Backprop conv
            g_W_conv = np.einsum('bdf,bdk->fk', g_conv, x_col) + L2 * W_conv
            g_b_conv = g_conv.sum(axis=(0, 1))

            grads = [g_W_conv, g_b_conv, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, K, F, H, C, then all float32 arrays in order
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<6i", magic, d, K, F, H, C)
    blob = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (F=16, K=5) + ReLU + global max/avg pool -> 32 features -> MLP(16->2) -> argmax.
 * Weights layout (float32, little-endian): magic(0x434F4E56), d, K, F, H, C,
 *   W_conv[F][K], b_conv[F], W1[2F][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], H = hd[4], C = hd[5];
    int PAD = K / 2;
    if (d != 64 || K != 5 || F != 16 || H != 16 || C != 2) {
        fprintf(stderr, "unexpected dims: d=%d K=%d F=%d H=%d C=%d\n", d, K, F, H, C); return 3;
    }
    long expected = 24 + 4L * (F * K + F + 2 * F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W1 = p; p += 2 * F * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(d * F * sizeof(float));
    float *feat = malloc(2 * F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1] (matches training)
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with same padding (edge replication)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    acc += xf[idx] * wf[kk];
                }
                conv_out[j * F + f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global max + avg pool
        for (int f = 0; f < F; f++) {
            float vmax = -1e30f, vsum = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > vmax) vmax = v;
                vsum += v;
            }
            feat[f] = vmax;
            feat[F + f] = vsum / d;
        }

        // MLP: fc1 (2F -> H) + ReLU
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < 2 * F; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // fc2 (H -> C)
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(feat); free(hidden); free(logits);
    if (x) free(x);
    return 0;
}
```