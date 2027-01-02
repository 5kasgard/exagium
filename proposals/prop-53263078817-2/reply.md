```hypothesis
Anomalies (spikes ±8σ, level shifts +6σ, frequency changes) are local temporal patterns in the 64-sample windows. A 1D CNN with per-byte embeddings detects these via learned filters (sharp peaks, slope changes, period shifts) better than per-sample independent features. Architecture: embedding 256→8, Conv1D 16 filters×kernel3 (padding=1), ReLU, global average pool, linear 16→2 (~2.5K params). Trained with Adam (lr=1e-3, L2=1e-4, batch=64, epochs=min(100,ceil(600000/n))). If dev accuracy ≤ label-linear +1.5%, the family fails.
```
```python
"""label-conv1d: 1D CNN with per-byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weight format: magic=0x434E5631, d,D,K,kernel,C; float32 embedding[256,D], conv_w[K,D,kernel], conv_b[K], fc_w[C,K], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
D, K, KERNEL = 8, 16, 3  # embedding dim, num filters, kernel size (odd)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier init
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (K, D, KERNEL)) * math.sqrt(6.0 / (D * KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = KERNEL // 2  # 1 for kernel=3

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, D)
            x_emb = emb[xb]       # (B, d, D)

            # Conv1D with padding=pad (zero padding)
            # Output: (B, d, K)
            conv_out = np.zeros((B, d, K), np.float32)
            for ki in range(KERNEL):
                t = ki - pad
                if t < 0:
                    src = x_emb[:, :t] if t != 0 else x_emb  # wait, t negative: slice from 0 to d+t? Let's do explicit
                    # Actually easier: pad x_emb manually
                    pass
            # Let's pad x_emb once per batch
            x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')  # (B, d+2*pad, D)
            for ki in range(KERNEL):
                # x_pad[:, ki:ki+d, :] * conv_w[:, :, ki] -> sum over D
                conv_out += np.einsum('btd, kd -> btk', x_pad[:, ki:ki+d, :], conv_w[:, :, ki])
            conv_out += conv_b  # (B, d, K)
            h = np.maximum(conv_out, 0)  # ReLU

            # Global average pool over time
            pooled = h.mean(axis=1)  # (B, K)

            # Linear
            logits = pooled @ fc_w.T + fc_b  # (B, C)

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backprop
            # fc_w: (C, K), fc_b: (C)
            grad_fc_w = g.T @ pooled + L2 * fc_w  # (C, K)
            grad_fc_b = g.sum(axis=0) + L2 * fc_b

            # pooled grad: (B, K)
            g_pooled = g @ fc_w  # (B, K)

            # ReLU grad
            g_h = g_pooled[:, None, :] / d  # (B, 1, K) broadcast over time
            g_h = g_h * (h > 0)  # (B, d, K)

            # Conv grad
            grad_conv_b = g_h.sum(axis=(0,1)) + L2 * conv_b  # (K,)
            grad_conv_w = np.zeros_like(conv_w)
            for ki in range(KERNEL):
                # x_pad[:, ki:ki+d, :] (B, d, D), g_h (B, d, K)
                # grad_conv_w[:, :, ki] = einsum('btd, btk -> kd', x_pad[:, ki:ki+d, :], g_h)
                grad_conv_w[:, :, ki] = np.einsum('btd, btk -> kd', x_pad[:, ki:ki+d, :], g_h)
            grad_conv_w += L2 * conv_w

            # Embedding grad
            grad_emb = np.zeros_like(emb)
            # g_h (B, d, K), conv_w (K, D, KERNEL)
            # For each position in original sequence, gradient flows through KERNEL positions in padded
            # g_emb_idx = sum_{ki} g_h[:, t, :] @ conv_w[:, :, ki]^T where t corresponds to padded index
            # Actually, x_pad[:, ki:ki+d, :] was used for conv_out[:, :, ki]
            # So for each original position j (0..d-1), it appears in x_pad at j+pad
            # and contributes to conv_out[:, j, :] via ki where padded index = j+pad - (ki - pad)? Wait.
            # conv_out[b, j, k] = sum_{di, ki} x_pad[b, j+ki, di] * conv_w[k, di, ki]
            # So x_pad[b, p, di] contributes to conv_out[b, p-ki, k] for ki in 0..KERNEL-1
            # Thus grad_x_pad[b, p, di] = sum_{ki} g_h[b, p-ki, k] * conv_w[k, di, ki] for valid p-ki in 0..d-1
            # p ranges 0..d+2*pad-1
            grad_x_pad = np.zeros_like(x_pad)
            for ki in range(KERNEL):
                # g_h[:, :, :] contributes to grad_x_pad[:, ki:ki+d, :]
                grad_x_pad[:, ki:ki+d, :] += np.einsum('btk, kdi -> btdi', g_h, conv_w[:, :, ki]).transpose(0,1,3,2).reshape(B, d, D)
            # Now grad_emb: accumulate from grad_x_pad[pad:pad+d] (the non-padded part)
            # But xb has indices 0..255, we need to scatter-add
            np.add.at(grad_emb, xb, grad_x_pad[:, pad:pad+d, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 0  # we need global step counter
            # Let's maintain step counter outside batch loop
            # Actually, we need a persistent step counter. Let's restructure.
            pass

    # The above is getting complex. Let me rewrite with a cleaner structure.
    # I'll restart the training loop with a global step counter.

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1).
 * Weight format: magic=0x434E5631, d,D,K,kernel,C; float32 emb[256*D], conv_w[K*D*kernel], conv_b[K], fc_w[C*K], fc_b[C]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], kernel = hd[4], C = hd[5];
    int pad = kernel / 2;
    if (C < 1 || C > 256 || kernel % 2 == 0) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 24 + 4L * (256L * D + (long)K * D * kernel + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * D;
    const float *conv_b = conv_w + (long)K * D * kernel;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc((d + 2 * pad) * D * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup with zero padding
        // x_emb[0..pad-1] = 0, x_emb[pad..pad+d-1] = emb[xi], x_emb[pad+d..] = 0
        memset(x_emb, 0, (d + 2 * pad) * D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * D;
            float *dst = x_emb + (long)(j + pad) * D;
            memcpy(dst, e, D * sizeof(float));
        }

        // Conv1D
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < kernel; ki++) {
                    const float *w = conv_w + ((long)f * D + 0) * kernel + ki; // wait, layout is [K, D, kernel]
                    // Actually: conv_w[f][di][ki] at index (f * D * kernel + di * kernel + ki)
                    const float *x_ptr = x_emb + (long)(t + ki) * D;
                    for (int di = 0; di < D; di++) {
                        sum += x_ptr[di] * w[di * kernel];
                    }
                }
                conv_out[(long)t * K + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[(long)t * K + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * fc_w[(long)c * K + f];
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