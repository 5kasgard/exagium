```hypothesis
We propose a 1D CNN family "label-cnn1d" with shared byte embedding, a single convolutional layer (kernel=3, 32 filters), ReLU, global max pooling, and a linear classifier. This should capture local temporal patterns (spikes, shifts, frequency changes) better than a linear model, while remaining extremely lightweight (≈20k parameters, ~100k FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (256 x E) -> Conv1D (K filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear (C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format: magic 0x434E4E31, int32 d,E,K,kernel,C; float32 embedding[256*E], conv_w[K*kernel*E], conv_b[K], lin_w[K*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding dimension
K = 32          # number of conv filters
KERNEL = 3      # kernel size (odd, padding=1)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    # He init for conv (fan_in = kernel*E)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL * E)), (K, KERNEL * E))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # Xavier for linear (fan_in = K)
    lin_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # [B, d] uint8
            yy = y[idx]         # [B]
            B = x.shape[0]

            # forward
            # embedding lookup: [B, d, E]
            x_emb = emb[x]      # (B, d, E)
            # im2col for convolution: each position takes kernel embeddings, padded
            # pad=1 on both sides -> length d
            # we'll do explicit convolution loops for clarity and backprop
            # but for speed we can use matrix multiplication with im2col
            # im2col: [B, d, KERNEL*E]
            col = np.zeros((B, d, KERNEL * E), np.float32)
            half = KERNEL // 2
            for k in range(KERNEL):
                pos = k - half
                src_idx = np.arange(d) + pos
                src_idx = np.clip(src_idx, 0, d - 1)
                col[:, :, k*E:(k+1)*E] = x_emb[np.arange(B)[:,None], src_idx]
            # conv: [B, d, K] = col @ conv_w.T + conv_b
            conv_out = col @ conv_w.T + conv_b   # (B, d, K)
            relu_out = np.maximum(conv_out, 0)
            # global max pooling over time
            pooled = relu_out.max(axis=1)        # (B, K)
            # linear
            logits = pooled @ lin_w + lin_b      # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # backward
            # linear
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T   # (B, K)

            # max pooling: gradient only to max positions
            # find max indices
            max_idx = relu_out.argmax(axis=1)     # (B, K)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    grad_relu[b, max_idx[b, k], k] = grad_pooled[b, k]

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # convolution weights
            grad_conv_w = grad_conv.transpose(2, 0, 1).reshape(K, -1) @ col.reshape(-1, KERNEL*E) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            # embedding gradient via col
            grad_col = grad_conv @ conv_w   # (B, d, KERNEL*E)
            grad_emb = np.zeros_like(emb)
            for k in range(KERNEL):
                pos = k - half
                src_idx = np.arange(d) + pos
                src_idx = np.clip(src_idx, 0, d - 1)
                # scatter add
                for b in range(B):
                    np.add.at(grad_emb, x[b, src_idx], grad_col[b, :, k*E:(k+1)*E])

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, K, KERNEL, C)
    # flatten all float32 arrays in order
    out = header
    for arr in [emb, conv_w, conv_b, lin_w, lin_b]:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    int d = hd[1], E = hd[2], K = hd[3], KERNEL = hd[4], C = hd[5];
    if (C != 2 || KERNEL != 3 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + K * KERNEL * E + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * KERNEL * E;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // temporary buffers
    float *x_emb = malloc((size_t)d * E * sizeof(float));
    float *conv_out = malloc((size_t)d * K * sizeof(float));
    float *pooled = malloc((size_t)K * sizeof(float));
    float *scores = malloc((size_t)C * sizeof(float));

    int half = KERNEL / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(x_emb + (long)t * E, e, E * sizeof(float));
        }

        // convolution with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int src = t + kk - half;
                    if (src < 0) src = 0;
                    else if (src >= d) src = d - 1;
                    const float *w = conv_w + (long)f * KERNEL * E + kk * E;
                    const float *in = x_emb + (long)src * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv_out[(long)t * K + f] = sum;
            }
        }

        // ReLU + global max pooling
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * K + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv > 0 ? maxv : 0;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * lin_w[(long)f * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(scores);
    if (x) free(x);
    return 0;
}
```