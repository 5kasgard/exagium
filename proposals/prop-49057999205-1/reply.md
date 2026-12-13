```hypothesis
Propose "label-conv": a character-level CNN with positional embeddings. The model embeds each of the 16 context bytes (65 classes) into a 32-dim space, adds learned positional embeddings, applies 1D convolutions (kernel sizes 1–4, 64 filters each), ReLU, global max-pooling, and a linear classifier to 65 classes. This captures local n-gram patterns efficiently and should exceed Kneser-Ney's 0.5157 dev accuracy while remaining fast at inference. Failure: dev accuracy ≤ 0.5157 or inference cost ≥ label-kn.
```

```python
"""label-conv: character-level CNN with positional embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
D = 32                     # embedding dimension
KERNEL_SIZES = [1, 2, 3, 4]
FILTERS_PER_KERNEL = 64    # total filters = 256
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

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already averaged over batch)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = rng.normal(0, 0.01, (C, D)).astype(np.float32)
    pos_embed = rng.normal(0, 0.01, (d, D)).astype(np.float32)

    conv_weights = []
    conv_biases = []
    total_filters = 0
    for k in KERNEL_SIZES:
        w = rng.normal(0, math.sqrt(2.0 / (k * D)), (FILTERS_PER_KERNEL, k, D)).astype(np.float32)
        b = np.zeros(FILTERS_PER_KERNEL, dtype=np.float32)
        conv_weights.append(w)
        conv_biases.append(b)
        total_filters += FILTERS_PER_KERNEL

    W_out = rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [embed, pos_embed] + [p for pair in zip(conv_weights, conv_biases) for p in pair] + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # ---- Forward ----
            # Embedding + positional
            seq = embed[xb] + pos_embed[None, :, :]          # (bs, d, D)

            # Convolution + ReLU + max-pool
            pooled = []
            conv_cache = []  # store (window_idx, filter_idx) for max positions
            for ki, k in enumerate(KERNEL_SIZES):
                w = conv_weights[ki]        # (F, k, D)
                b = conv_biases[ki]         # (F,)
                F = FILTERS_PER_KERNEL
                out_len = d - k + 1
                # Compute all windows: (bs, out_len, F)
                conv_out = np.zeros((bs, out_len, F), dtype=np.float32)
                for start in range(out_len):
                    window = seq[:, start:start + k, :]          # (bs, k, D)
                    # (bs, k, D) @ (F, k, D)^T -> (bs, F)  using einsum
                    conv_out[:, start, :] = np.einsum('bkd,fkd->bf', window, w) + b
                # ReLU
                conv_out = np.maximum(conv_out, 0)
                # Max-pool over positions
                max_vals = conv_out.max(axis=1)                 # (bs, F)
                max_pos = conv_out.argmax(axis=1)               # (bs, F)
                pooled.append(max_vals)
                conv_cache.append((max_pos, ki))                # store for backward

            pooled_all = np.concatenate(pooled, axis=1)         # (bs, total_filters)

            # Linear output
            logits = pooled_all @ W_out + b_out                 # (bs, C)

            # ---- Loss & gradient ----
            g_logits = softmax_cross_entropy_grad(logits, yb)   # (bs, C)

            # Backprop linear
            g_W_out = pooled_all.T @ g_logits + L2 * W_out
            g_b_out = g_logits.sum(axis=0)
            g_pooled = g_logits @ W_out.T                       # (bs, total_filters)

            # Backprop max-pool + conv
            g_seq = np.zeros_like(seq)
            g_conv_weights = [np.zeros_like(w) for w in conv_weights]
            g_conv_biases = [np.zeros_like(b) for b in conv_biases]

            filter_offset = 0
            for ki, k in enumerate(KERNEL_SIZES):
                F = FILTERS_PER_KERNEL
                max_pos, _ = conv_cache[ki]
                g_pool_part = g_pooled[:, filter_offset:filter_offset + F]   # (bs, F)
                filter_offset += F

                # Gradient through max-pool: only max positions get gradient
                g_conv_out = np.zeros((bs, d - k + 1, F), dtype=np.float32)
                for b_idx in range(bs):
                    for f in range(F):
                        g_conv_out[b_idx, max_pos[b_idx, f], f] = g_pool_part[b_idx, f]

                # Gradient through ReLU (already zero where conv_out <= 0, but we need conv_out values)
                # We didn't store conv_out; recompute or store. For simplicity, recompute.
                conv_out = np.zeros((bs, d - k + 1, F), dtype=np.float32)
                for start in range(d - k + 1):
                    window = seq[:, start:start + k, :]
                    conv_out[:, start, :] = np.einsum('bkd,fkd->bf', window, conv_weights[ki]) + conv_biases[ki]
                relu_mask = (conv_out > 0).astype(np.float32)
                g_conv_out *= relu_mask

                # Gradient for conv weights and biases
                for start in range(d - k + 1):
                    window = seq[:, start:start + k, :]          # (bs, k, D)
                    g_w = np.einsum('bf,bkd->fkd', g_conv_out[:, start, :], window) / bs
                    g_conv_weights[ki] += g_w + L2 * conv_weights[ki]
                    g_conv_biases[ki] += g_conv_out[:, start, :].sum(axis=0) / bs

                    # Gradient for input sequence
                    g_window = np.einsum('bf,fkd->bkd', g_conv_out[:, start, :], conv_weights[ki])
                    g_seq[:, start:start + k, :] += g_window

            # Gradient for embeddings and positional embeddings
            g_embed = np.zeros_like(embed)
            g_pos_embed = np.zeros_like(pos_embed)
            for b_idx in range(bs):
                for pos in range(d):
                    byte = xb[b_idx, pos]
                    g_embed[byte] += g_seq[b_idx, pos]
                    g_pos_embed[pos] += g_seq[b_idx, pos]

            grads = [g_embed, g_pos_embed]
            for gw, gb in zip(g_conv_weights, g_conv_biases):
                grads.append(gw)
                grads.append(gb)
            grads.append(g_W_out)
            grads.append(g_b_out)

            # Adam update
            t = epoch * steps_per_epoch + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # Format: magic, d, D, C, num_kernels, kernel_sizes..., filters_per_kernel,
    # then embed (C*D), pos_embed (d*D),
    # for each kernel: conv_weights (F*k*D), conv_bias (F),
    # finally W_out (total_filters*C), b_out (C)
    magic = 0x434F4E56  # 'CONV'
    num_kernels = len(KERNEL_SIZES)
    total_filters = num_kernels * FILTERS_PER_KERNEL

    header = struct.pack("<6i", magic, d, D, C, num_kernels, FILTERS_PER_KERNEL)
    header += struct.pack(f"<{num_kernels}i", *KERNEL_SIZES)

    out = header
    out += embed.astype("<f4").tobytes()
    out += pos_embed.astype("<f4").tobytes()
    for ki in range(num_kernels):
        out += conv_weights[ki].astype("<f4").tobytes()
        out += conv_biases[ki].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;

    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];          // 16
    int D = hd[2];          // 32
    int C = hd[3];          // 65
    int num_kernels = hd[4];
    int F = hd[5];          // filters per kernel
    if (num_kernels <= 0 || F <= 0 || d != 16 || C != 65) { fprintf(stderr, "bad header dims\n"); return 3; }

    int *kernel_sizes = (int *)(hd + 6);
    size_t offset = 6 + num_kernels;
    float *ptr = (float *)(hd + offset);

    // Embeddings
    float *embed = ptr; ptr += C * D;
    float *pos_embed = ptr; ptr += d * D;

    // Convolution weights and biases
    float **conv_w = malloc(num_kernels * sizeof(float *));
    float **conv_b = malloc(num_kernels * sizeof(float *));
    int total_filters = 0;
    for (int ki = 0; ki < num_kernels; ki++) {
        int k = kernel_sizes[ki];
        conv_w[ki] = ptr; ptr += F * k * D;
        conv_b[ki] = ptr; ptr += F;
        total_filters += F;
    }

    // Output layer
    float *W_out = ptr; ptr += total_filters * C;
    float *b_out = ptr; ptr += C;

    // Validate total size
    if ((unsigned char *)ptr != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *seq = malloc(d * D * sizeof(float));
    float *conv_out = malloc((d * F) * sizeof(float));  // max needed: (d - 1 + 1) * F
    float *pooled = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + positional
        for (int p = 0; p < d; p++) {
            unsigned char byte = xi[p];
            const float *e = embed + byte * D;
            const float *pe = pos_embed + p * D;
            float *s = seq + p * D;
            for (int j = 0; j < D; j++) s[j] = e[j] + pe[j];
        }

        // Convolution + ReLU + max-pool
        int filter_idx = 0;
        for (int ki = 0; ki < num_kernels; ki++) {
            int ksz = kernel_sizes[ki];
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            int out_len = d - ksz + 1;

            for (int f = 0; f < F; f++) {
                float max_val = -INFINITY;
                for (int start = 0; start < out_len; start++) {
                    float sum = b[f];
                    for (int kk = 0; kk < ksz; kk++) {
                        const float *s = seq + (start + kk) * D;
                        const float *fw = w + (f * ksz + kk) * D;
                        for (int j = 0; j < D; j++) sum += s[j] * fw[j];
                    }
                    if (sum > max_val) max_val = sum;
                }
                pooled[filter_idx++] = max_val > 0.0f ? max_val : 0.0f;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) logits[c] = b_out[c];
        for (int f = 0; f < total_filters; f++) {
            float pf = pooled[f];
            if (pf == 0.0f) continue;
            const float *wrow = W_out + f * C;
            for (int c = 0; c < C; c++) logits[c] += pf * wrow[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(seq); free(conv_out); free(pooled); free(logits);
    free(conv_w); free(conv_b); free(wb); if (x) free(x);
    return 0;
}
```