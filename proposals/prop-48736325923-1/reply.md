```hypothesis
Propose a 1D convolutional neural network over learned character embeddings (label-cnn).
The CNN captures local n-gram patterns via shared filters, and global max-pooling gives position
invariance; this is a classic strong architecture for character-level language modeling.
With embedding size 32, 64 filters of width 3, and a single dense output layer, the model has
~19k parameters and should exceed the 0.5157 dev accuracy of interpolated Kneser-Ney.
If dev accuracy ≤ 0.5157, the hypothesis is falsified.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split used)
E = 32          # embedding dimension
F = 64          # number of filters
K = 3           # filter width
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
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    emb = (rng.normal(0, math.sqrt(1.0 / E), (256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward
            e = emb[xb]                     # (bs, d, E)
            # Convolution valid: output length d-K+1 = 14
            conv_out = np.zeros((bs, d - K + 1, F), np.float32)
            for f in range(F):
                for p in range(d - K + 1):
                    window = e[:, p:p+K, :]          # (bs, K, E)
                    conv_out[:, p, f] = np.sum(window * W_conv[f], axis=(1,2)) + b_conv[f]
            h = np.maximum(conv_out, 0)     # ReLU
            pooled = h.max(axis=1)          # (bs, F)
            logits = pooled @ W_dense + b_dense   # (bs, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # Backward
            grad_W_dense = pooled.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_dense.T

            grad_h = np.zeros_like(h)
            # max-pooling gradient: route to max positions
            max_pos = h.argmax(axis=1)      # (bs, F)
            for b in range(bs):
                for f in range(F):
                    grad_h[b, max_pos[b, f], f] = grad_pooled[b, f]

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_emb = np.zeros_like(emb)

            for f in range(F):
                for p in range(d - K + 1):
                    window = e[:, p:p+K, :]          # (bs, K, E)
                    g = grad_h[:, p, f][:, None, None]  # (bs, 1, 1)
                    grad_W_conv[f] += np.sum(g * window, axis=0)
                    grad_b_conv[f] += g.sum()
                    # gradient wrt embeddings
                    for k in range(K):
                        np.add.at(grad_emb, xb[:, p+k], g * W_conv[f, k])

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, F, K, C; then arrays in order
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    blob = (header +
            emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() +
            b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 24
        + 4L * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + F * K * E;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d - K + 1; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb + (size_t)xi[p + kk] * E;
                    const float *w = W_conv + ((size_t)f * K + kk) * E;
                    for (int e_idx = 0; e_idx < E; e_idx++)
                        sum += e[e_idx] * w[e_idx];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int p = 1; p < d - K + 1; p++)
                if (conv_out[p * F + f] > mx) mx = conv_out[p * F + f];
            pooled[f] = mx;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * W_dense[(size_t)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```