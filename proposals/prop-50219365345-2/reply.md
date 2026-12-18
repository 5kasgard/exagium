```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small 1D CNN with 8 filters of kernel 5 can detect these motifs; global pooling gives translation invariance and a tiny dense head classifies. This adds only ~200 float32 weights vs. label-linear's ~16k, so inference stays extremely fast while capturing non-linear local structure.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item ≥ 2× label-linear.
```

```python
"""label-conv1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=5, padding='same', ReLU)
-> GlobalAvgPool -> Dense(2) -> softmax. Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS = 8
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2  # same padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score normalization (ordinal features)
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sigma)  # (n, d)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # Conv: (num_filters, kernel_size)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) *
              math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Dense: (num_filters, C)
    W_dense = (rng.uniform(-1, 1, (NUM_FILTERS, C)) *
               math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Helper: forward pass returning logits and cache for backward
    def forward(Z):
        # Z: (batch, d)
        batch = Z.shape[0]
        # Conv with same padding (pad with zeros, which correspond to mean after norm)
        padded = np.pad(Z, ((0, 0), (PADDING, PADDING)), mode='constant')  # (batch, d + 2*pad)
        conv_out = np.zeros((batch, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += padded[:, k:k+d] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        relu_out = np.maximum(conv_out, 0)  # (batch, d, NUM_FILTERS)
        pool_out = relu_out.mean(axis=1)    # (batch, NUM_FILTERS)
        logits = pool_out @ W_dense + b_dense  # (batch, C)
        return logits, (Z, padded, conv_out, relu_out, pool_out)

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)  # dL/dlogits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z, yy = X_norm[idx], y[idx]
            logits, cache = forward(Z)
            g_logits = softmax_grad(logits, yy)  # (batch, C)

            # Backprop
            Z_b, padded, conv_out, relu_out, pool_out = cache
            batch = Z_b.shape[0]

            # Dense grads
            g_W_dense = pool_out.T @ g_logits + L2 * W_dense  # (NUM_FILTERS, C)
            g_b_dense = g_logits.sum(axis=0)                  # (C,)

            # Pooling grad: (batch, NUM_FILTERS)
            g_pool = g_logits @ W_dense.T  # (batch, NUM_FILTERS)
            g_pool /= d  # because mean over d positions

            # ReLU grad
            g_relu = g_pool[:, None, :] * (conv_out > 0)  # (batch, d, NUM_FILTERS)

            # Conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            # g_padded not needed further
            for f in range(NUM_FILTERS):
                g_b_conv[f] = g_relu[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    # padded[:, k:k+d] * g_relu[:, :, f] summed over batch and d
                    g_W_conv[f, k] = (padded[:, k:k+d] * g_relu[:, :, f]).sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434F4E56 ('CONV')
    # Order: magic, d, NUM_FILTERS, KERNEL_SIZE, C
    # Then: mu[d], sigma[d], W_conv[NUM_FILTERS, KERNEL_SIZE], b_conv[NUM_FILTERS],
    #       W_dense[NUM_FILTERS, C], b_dense[C]
    header = struct.pack("<5i", 0x434F4E56, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mu.tobytes() + sigma.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() + b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d, F, K, C
 *   float32 mu[d], sigma[d]
 *   float32 W_conv[F][K], b_conv[F]
 *   float32 W_dense[F][C], b_dense[C]
 * All floats are IEEE-754 float32 (C float). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;  // 2
    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sigma = mu + d;
    const float *W_conv = sigma + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *padded = malloc(sizeof(float) * (d + 2*PAD));
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sigma[j];

        // Pad with zeros (mean after normalization)
        memset(padded, 0, sizeof(float) * (d + 2*PAD));
        memcpy(padded + PAD, norm, sizeof(float) * d);

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) acc += padded[j + kk] * wf[kk];
                conv_out[j * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = b_dense[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_dense[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```