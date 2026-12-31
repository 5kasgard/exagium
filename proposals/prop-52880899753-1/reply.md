```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The data are 64-step quantized sinusoids; anomalies are local (spike, level shift, frequency change). A tiny 1D CNN with 8 filters of kernel 3 can learn local temporal motifs that a per-position linear model misses, while staying extremely cheap (≈2k ops/item). The per-position z-scoring is kept and fused into the first-layer weights via a lookup table per byte value, so inference remains a few table lookups, adds, and a small dense layer.
Failure signal: If dev accuracy ≤ label-linear (≈0.9695) or instructions/item exceed 10k, the design does not justify its complexity.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel 3, padding 1) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434F4E31) int32, d int32, F int32, K int32, C int32
  mean[d] float32, inv_std[d] float32
  W_conv[F][K] float32, b_conv[F] float32
  W_fc[C][F] float32, b_fc[C] float32
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # 8 filters, kernel 3 (padding 1 -> output length = d)
PAD = K // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k, pad):          # x: (B, d) -> (B, d, k)
    B, d = x.shape
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (B, d, k)
    return cols.reshape(B, d, k)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score statistics
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    # normalize once for training
    Znorm = (Xf - mean) * inv_std            # (n, d)
    n = Znorm.shape[0]

    # parameters
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc   = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    b_fc   = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Znorm[idx].astype(np.float32)      # (B, d)
            yy = y[idx]

            # forward
            col = im2col(z, K, PAD)                # (B, d, K)
            conv_out = col @ W_conv.T + b_conv     # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)       # (B, F)
            logits = pool_out @ W_fc.T + b_fc      # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # backward
            grad_pool = grad_logits @ W_fc         # (B, F)
            grad_relu = grad_pool[:, None, :] * (conv_out > 0)  # (B, d, F)
            grad_W_conv = np.einsum('bdk, bdf -> fk', col, grad_relu) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0,1)) + L2 * b_conv
            grad_W_fc = grad_logits.T @ pool_out + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0) + L2 * b_fc
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # fuse normalization into first-layer lookup tables: T[d][256][F]
    # For each position j and byte value b: normalized = (b - mean[j]) * inv_std[j]
    # Then contribution to filter f: normalized * W_conv[f, k] for each kernel offset k.
    # But convolution slides over positions, so we need to add contributions for each offset.
    # We can precompute for each position j, each byte value, the vector of length F that
    # this byte adds to the *pre-activation* of filter f at output position j (after padding).
    # Since padding=1, output position j corresponds to input window [j-1, j, j+1].
    # So byte at input position p contributes to output positions p-1, p, p+1 (with kernel weights K[0], K[1], K[2]).
    # We'll build a table T[p][byte][f] = sum_{k where p-k in {0..d-1}} normalized(p, byte) * W_conv[f, k]
    # where k is kernel index (0..K-1) and output position = p - (K//2) + k.
    # Actually, easier: in inference we will do the convolution by looping over output positions.
    # We can precompute for each input position p and byte value, the normalized value.
    # Then in inference we multiply by W_conv on the fly. But the example fuses the first linear layer.
    # To keep inference simple and fast, we can precompute the normalized values per position per byte
    # and store them, then do the convolution with the learned weights.
    # However, the example's infer.c does a dot product per position with a table T[d][256][W].
    # We can do similar: precompute for each input position p, each byte, the normalized float.
    # Then in inference, we load normalized values for the 64 positions, then do conv.
    # But the weights file must be self-contained. We'll store mean and inv_std, and do normalization in C.
    # That's only 64 subtractions and multiplications per sample, which is negligible.
    # So we'll store mean and inv_std, and the conv/FC weights.

    # Write weights
    magic = 0x434F4E31  # 'CON1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += np.array(mean, dtype=np.float32).tobytes()
    out += np.array(inv_std, dtype=np.float32).tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (F filters, kernel K, padding 1) + ReLU + global avg pool + linear.
 * Weights layout (see train.py). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int pad = K / 2;
    long expected = 20L + 4L * d * 2 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // convolution with padding=1, stride=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) {
                        acc += norm[idx] * W_conv[f * K + kk];
                    }
                }
                conv_out[j * F + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_fc[c * F + f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```