```hypothesis
Family: label-conv1d – a 1D convolutional network over the 16-byte context with shared embeddings, a single conv layer (kernel=3, 64 filters), global max-pooling, and a linear output. Convolutions capture local n-gram patterns with weight sharing, outperforming fixed n-gram models like Kneser-Ney on this character-level task while staying fast. If dev accuracy ≤ 0.5157 or inference cost exceeds label-linear by >2×, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN over 16-byte context with embeddings, conv(k=3, 64 filters), ReLU, global max-pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # He initialization for embeddings and conv weights
    embed = (rng.normal(0, math.sqrt(2.0 / 256), (256, EMBED_DIM))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (EMBED_DIM * KERNEL_SIZE)), (NUM_FILTERS, KERNEL_SIZE, EMBED_DIM))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = KERNEL_SIZE // 2

    for epoch in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            emb = embed[xb]                      # (B, d, E)
            # pad time dimension
            emb_pad = np.pad(emb, ((0,0), (pad, pad), (0,0)), mode='constant')  # (B, d+2, E)
            # conv: (B, d, F)
            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for t in range(d):
                    window = emb_pad[:, t:t+KERNEL_SIZE, :]  # (B, K, E)
                    conv_out[:, t, f] = np.sum(window * conv_w[f], axis=(1,2)) + conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = np.max(relu_out, axis=1)   # (B, F)
            logits = pool_out @ fc_w + fc_b       # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # Backward
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = np.sum(grad_logits, axis=0)
            grad_pool = grad_logits @ fc_w.T      # (B, F)

            # Max-pool backward: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            max_pos = np.argmax(relu_out, axis=1)  # (B, F)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_pos[b, f], f] = grad_pool[b, f]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_emb_pad = np.zeros_like(emb_pad)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = np.sum(grad_conv[:, :, f])
                for t in range(d):
                    window = emb_pad[:, t:t+KERNEL_SIZE, :]  # (B, K, E)
                    g = grad_conv[:, t, f, np.newaxis, np.newaxis]  # (B,1,1)
                    grad_conv_w[f] += np.sum(g * window, axis=0) + L2 * conv_w[f]
                    grad_emb_pad[:, t:t+KERNEL_SIZE, :] += g * conv_w[f]

            # Embedding gradient (remove padding)
            grad_emb = grad_emb_pad[:, pad:pad+d, :]  # (B, d, E)
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, xb, grad_emb)

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, embed_dim, num_filters, kernel_size, C
    magic = 0x434F4E56  # 'CONV'
    hdr = struct.pack("<6i", magic, d, EMBED_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    body = (embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 24
        + (long)256 * E * 4
        + (long)F * K * E * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(wb + 24);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc((d + 2) * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup with zero padding
        memset(emb_buf, 0, (d + 2) * E * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *src = embed + xi[t] * E;
            float *dst = emb_buf + (t + pad) * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Convolution
        for (int f = 0; f < F; f++) {
            const float *fw = conv_w + (long)f * K * E;
            float fb = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = fb;
                for (int kk = 0; kk < K; kk++) {
                    const float *win = emb_buf + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += win[e] * fw[kk * E + e];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global max-pool over time
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```