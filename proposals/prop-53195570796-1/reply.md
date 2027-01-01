```hypothesis
We propose a 1D convolutional neural network (label-cnn1d) with 16 filters of kernel size 5, followed by global average pooling and a dense layer. This architecture captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses, while remaining extremely lightweight: only ~1.5k multiply-adds per window. We expect it to surpass label-linear accuracy on the dev set. If dev accuracy does not improve by at least 0.5% over label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1D (F filters, kernel K, valid) -> ReLU
-> GlobalAvgPool -> Dense (C classes). Adam lr=1e-3, L2=1e-4, batch=64,
epochs=min(100, ceil(600000/n)). Weights exported as little-endian float32."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
F = 16          # number of filters
K = 5           # kernel size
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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization on all training data
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    n = X_norm.shape[0]
    out_len = d - K + 1

    # Initialize weights
    # Conv: (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Dense: (F, C)
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)

            # Forward
            # Conv
            z = np.zeros((len(yy), out_len, F), np.float32)
            for f in range(F):
                for k in range(K):
                    z[:, :, f] += x[:, k:k+out_len] * W_conv[f, k]
                z[:, :, f] += b_conv[f]
            a = np.maximum(z, 0)
            p = a.mean(axis=1)       # (B, F)
            logits = p @ W_dense + b_dense  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)

            # Backward
            grad_W_dense = p.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)

            grad_p = grad_logits @ W_dense.T               # (B, F)
            grad_a = grad_p[:, None, :] / out_len          # (B, 1, F)
            grad_z = grad_a * (z > 0)                      # (B, out_len, F)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(x[:, k:k+out_len] * grad_z[:, :, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_z[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_dense.astype("<f4").tobytes() +
        b_dense.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - K + 1;

    // Expected size: header(20) + mean[64] + std[64] + W_conv[F*K] + b_conv[F] + W_dense[F*C] + b_dense[C]
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wbuf + 20);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * out_len * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * wf[kk];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < out_len; p++) {
                sum += conv_out[p * F + f];
            }
            pool[f] = sum / out_len;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(pool); free(logits);
    free(wbuf); if (x) free(x);
    return 0;
}
```