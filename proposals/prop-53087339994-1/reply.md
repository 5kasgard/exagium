```hypothesis
Anomaly types (spike, level shift, frequency change) are local temporal patterns in 64-sample windows.
A 1D convolutional layer (kernel=3) with byte embeddings captures these patterns better than per-sample linear models.
Global average pooling aggregates temporal evidence efficiently. With 8-dim embeddings and 16 filters (~2.5K params),
the model should beat label-linear accuracy at similar CPU cost (~25K FLOPs/item). Failure: no dev accuracy gain.
```

```python
"""label-conv1d: 1D conv + global pool for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: byte embedding (256xE) -> conv1d (K filters, kernel 3, padding=1) -> ReLU -> global avg pool -> linear (C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E, K, KS = 8, 16, 3  # embed_dim, num_filters, kernel_size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434F4E56  # 'CONV'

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
    rng = np.random.default_rng(SEED)

    # params: embed[256,E], W_conv[K,3,E], b_conv[K], W_out[K,C], b_out[C]
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (K, KS, E)) * math.sqrt(6.0 / (KS * E))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_out = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [embed, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # forward
            x_emb = embed[xb]                     # (B, d, E)
            x_pad = np.pad(x_emb, ((0,0),(1,1),(0,0)), mode='edge')  # (B, d+2, E)
            # patches (B, d, KS, E)
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, KS, axis=1)[:, :, 0, :]  # (B, d, KS, E)
            patches_flat = patches.reshape(B * d, KS * E)           # (B*d, KS*E)
            W_conv_flat = W_conv.reshape(K, KS * E)                 # (K, KS*E)
            conv = patches_flat @ W_conv_flat.T + b_conv            # (B*d, K)
            conv = conv.reshape(B, d, K)
            relu = np.maximum(conv, 0)
            pooled = relu.mean(axis=1)                              # (B, K)
            scores = pooled @ W_out + b_out                         # (B, C)

            # softmax grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            g_out = (probs / B).astype(np.float32)                  # (B, C)

            # grads
            grad_W_out = pooled.T @ g_out + L2 * W_out
            grad_b_out = g_out.sum(axis=0)
            d_pooled = g_out @ W_out.T                              # (B, K)
            d_relu = (d_pooled[:, None, :] / d) * (conv > 0)        # (B, d, K)
            d_relu_flat = d_relu.reshape(B * d, K)
            grad_W_conv_flat = d_relu_flat.T @ patches_flat + L2 * W_conv_flat
            grad_W_conv = grad_W_conv_flat.reshape(K, KS, E)
            grad_b_conv = d_relu_flat.sum(axis=0)
            d_patches_flat = d_relu_flat @ W_conv_flat              # (B*d, KS*E)
            d_patches = d_patches_flat.reshape(B, d, KS, E)

            # backprop to embeddings (col2im with edge padding)
            d_emb = np.zeros((B, d, E), np.float32)
            for di in range(KS):
                offset = di - 1
                src = np.clip(np.arange(d) + offset, 0, d - 1)
                d_emb[:, src, :] += d_patches[:, :, di, :]

            grad_embed = np.zeros((256, E), np.float32)
            for i in range(B):
                for j in range(d):
                    grad_embed[xb[i, j]] += d_emb[i, j]

            grads = [grad_embed, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    out = struct.pack("<6i", MAGIC, d, E, K, KS, C)
    out += embed.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    int d = hd[1], E = hd[2], K = hd[3], KS = hd[4], C = hd[5];
    if (KS != 3 || C != 2 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + K * KS * E + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += 256 * E;
    const float *W_conv = p; p += K * KS * E;
    const float *b_conv = p; p += K;
    const float *W_out = p; p += K * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(sizeof(float) * d * E);
    float *pad_buf = malloc(sizeof(float) * (d + 2) * E);
    float *conv_buf = malloc(sizeof(float) * d * K);
    float *pooled = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(emb_buf + j * E, e, E * sizeof(float));
        }
        // pad edge
        memcpy(pad_buf, emb_buf, E * sizeof(float));
        memcpy(pad_buf + E, emb_buf, d * E * sizeof(float));
        memcpy(pad_buf + (d + 1) * E, emb_buf + (d - 1) * E, E * sizeof(float));

        // conv1d
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int di = 0; di < KS; di++) {
                    const float *w = W_conv + (f * KS + di) * E;
                    const float *in = pad_buf + (j + di) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv_buf[j * K + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global avg pool
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_buf[j * K + f];
            pooled[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_out[f * C + c];
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```