```hypothesis
We propose a 1D CNN family (label-cnn1d) that exploits local temporal structure in the 64-sample windows. Anomalies (spikes, level shifts, frequency changes) manifest as local patterns that convolutional filters can detect more efficiently than a linear model. The model uses a single convolutional layer with 16 filters of kernel size 3, followed by global average pooling and a linear classifier. This adds minimal compute (approx 64*16*3 = 3084 multiply-adds per item) while capturing translation-invariant features. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis is falsified.
```

```python
"""label-cnn1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->16, kernel=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(16->C).
Trained with Adam (lr=3e-3, L2=1e-4), batch=64, epochs up to 200 (sample budget 600k). Deterministic seed=1.
Weights format: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 200
F, K = 16, 3  # filters, kernel size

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # Initialize parameters
    # conv_w: (F, K), conv_b: (F,)
    # fc_w: (F, C), fc_b: (C,)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    pad = K // 2
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward conv
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((b, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pooling
            h_pool = h.mean(axis=1)  # (b, F)
            # Linear
            logits = h_pool @ fc_w + fc_b  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b  # (b, C)

            # Backward linear
            grad_fc_w = h_pool.T @ probs  # (F, C)
            grad_fc_b = probs.sum(axis=0)  # (C,)
            grad_h_pool = probs @ fc_w.T   # (b, F)

            # Backward pooling
            grad_h = grad_h_pool[:, np.newaxis, :] / d  # (b, 1, F) -> broadcast to (b, d, F)

            # Backward ReLU
            grad_conv_out = grad_h * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv_out[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (grad_conv_out[:, :, f] * x_pad[:, k:k+d]).sum()

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    int pad = K / 2;
    long expected = 20L + 4L * d + 4L * d + 4L * F * K + 4L * F + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *h_pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=pad, stride=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * conv_w[(long)f * K + kk];
                    }
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * F + f];
            h_pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += h_pool[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(h_pool); free(logits);
    if (x) free(x);
    return 0;
}
```