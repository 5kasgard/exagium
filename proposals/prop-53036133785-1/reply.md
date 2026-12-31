```hypothesis
Family: label-cnn1d. Learned per-position byte embeddings (64×256×E) followed by a 1D convolution (kernel 3, C1 channels), ReLU, global average pooling, and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN on learned per-position byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format: magic 0x434E4E31, int32 d,E,C1,K,C; float32 embed[d][256][E], conv_w[C1][E][K], conv_b[C1], lin_w[C1][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 8          # embedding dimension
C1 = 16        # conv output channels
K = 3          # kernel size (odd)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view replacement for older numpy."""
    from numpy.lib.stride_tricks import as_strided
    if not isinstance(window_shape, tuple):
        window_shape = (window_shape,)
    in_shape = x.shape
    if axis < 0:
        axis += len(in_shape)
    new_shape = in_shape[:axis] + (in_shape[axis] - window_shape[0] + 1,) + window_shape + in_shape[axis+1:]
    new_strides = x.strides[:axis] + (x.strides[axis],) + x.strides[axis:axis+1] + x.strides[axis+1:]
    return as_strided(x, shape=new_shape, strides=new_strides, writeable=False)

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of mean cross-entropy loss w.r.t logits."""
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embed: (d, 256, E)
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv_weight: (C1, E, K)
    conv_w = (rng.uniform(-1, 1, (C1, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(C1, np.float32)
    # linear_weight: (C1, C)
    lin_w = (rng.uniform(-1, 1, (C1, C)) * math.sqrt(6.0 / C1)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb_seq = np.stack([embed[j, xb[:, j], :] for j in range(d)], axis=1)
            # Pad for convolution (padding=1)
            pad_emb = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
            # Sliding windows: (B, d, E, K)
            windows = sliding_window_view(pad_emb, K, axis=1)
            # Convolution: (B, d, C1)
            conv_out = np.einsum('bdek,cek->bdc', windows, conv_w) + conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = relu_out.mean(axis=1)  # (B, C1)
            # Linear
            logits = pooled @ lin_w + lin_b  # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            # Linear
            grad_lin_w = pooled.T @ grad_logits
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T  # (B, C1)

            # Pooling
            grad_relu = grad_pooled[:, None, :] / d  # (B, 1, C1) -> broadcast to (B, d, C1)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (B, d, C1)

            # Convolution
            grad_conv_w = np.einsum('bdc,bdek->cek', grad_conv, windows)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_windows = np.einsum('bdc,cek->bdek', grad_conv, conv_w)  # (B, d, E, K)

            # Unpad: accumulate grad_windows into grad_pad_emb
            grad_pad_emb = np.zeros_like(pad_emb)
            for k in range(K):
                grad_pad_emb[:, k:k+d, :] += grad_windows[:, :, :, k]
            grad_emb_seq = grad_pad_emb[:, 1:d+1, :]  # (B, d, E)

            # Embedding gradients
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(grad_embed[j], xb[:, j], grad_emb_seq[:, j, :])

            # L2 regularization
            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, C1, K, C)
    # Flatten in order: embed, conv_w, conv_b, lin_w, lin_b
    embed = embed.astype("<f4")
    conv_w = conv_w.astype("<f4")
    conv_b = conv_b.astype("<f4")
    lin_w = lin_w.astype("<f4")
    lin_b = lin_b.astype("<f4")
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(embed.tobytes())
        f.write(conv_w.tobytes())
        f.write(conv_b.tobytes())
        f.write(lin_w.tobytes())
        f.write(lin_b.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C1 = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || K != 3 || E != 8 || C1 != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 24 +
        (long)d * 256 * E * 4 +
        (long)C1 * E * K * 4 +
        (long)C1 * 4 +
        (long)C1 * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += d * 256 * E;
    const float *conv_w = p; p += C1 * E * K;
    const float *conv_b = p; p += C1;
    const float *lin_w = p; p += C1 * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb_seq = malloc(d * E * sizeof(float));
    float *pad_emb = malloc((d + 2) * E * sizeof(float));
    float *conv_out = malloc(d * C1 * sizeof(float));
    float *pooled = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + (j * 256 + xi[j]) * E;
            memcpy(emb_seq + j * E, e, E * sizeof(float));
        }

        // Pad (zeros at t=-1 and t=d)
        memset(pad_emb, 0, (d + 2) * E * sizeof(float));
        memcpy(pad_emb + E, emb_seq, d * E * sizeof(float));

        // Convolution (padding=1, stride=1)
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C1; c++) {
                float sum = conv_b[c];
                for (int e = 0; e < E; e++) {
                    for (int kk = 0; kk < K; kk++) {
                        float w = conv_w[(c * E + e) * K + kk];
                        float in = pad_emb[(t + kk) * E + e];
                        sum += w * in;
                    }
                }
                conv_out[t * C1 + c] = sum;
            }
        }

        // ReLU and accumulate for pooling
        memset(pooled, 0, C1 * sizeof(float));
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C1; c++) {
                float v = conv_out[t * C1 + c];
                if (v > 0) pooled[c] += v;
            }
        }
        for (int c = 0; c < C1; c++) pooled[c] /= d;

        // Linear
        for (int cls = 0; cls < C; cls++) {
            float sum = lin_b[cls];
            for (int c = 0; c < C1; c++) sum += pooled[c] * lin_w[c * C + cls];
            logits[cls] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) if (logits[cls] > logits[best]) best = (unsigned char)cls;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```