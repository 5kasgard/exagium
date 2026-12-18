```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. label-linear uses a bag-of-bytes representation that ignores order; a small 1D CNN (16 filters, kernel 5) captures local temporal structure while remaining extremely fast and tiny (≈130 parameters). Global average pooling yields translation-invariant features, and a final linear layer gives the binary decision.
Failure signal: If dev accuracy does not exceed label-linear by at least 1% (or matches it at higher CPU cost), the hypothesis is not supported.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (d,1) -> Conv1D(F=16, K=5, padding='same') -> ReLU -> GlobalAvgPool -> Dense(C=2).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 conv_W[F][K], conv_b[F], dense_W[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5  # filters, kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize bytes to [-1, 1] (original signal range approx [-4,4] quantized to 0..255)
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # shape (n, d)

    rng = np.random.default_rng(SEED)
    # Xavier init for conv: fan_in = K, fan_out = F
    scale = math.sqrt(6.0 / (K + F))
    conv_W = rng.uniform(-scale, scale, (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Dense layer: fan_in = F, fan_out = C
    scale2 = math.sqrt(6.0 / (F + C))
    dense_W = rng.uniform(-scale2, scale2, (F, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    half_k = K // 2
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, d)
            yy = y[idx]         # (b,)

            # Forward
            b = x.shape[0]
            # Convolution with padding='same'
            conv_out = np.zeros((b, d, F), np.float32)
            for f in range(F):
                w = conv_W[f]
                for kk in range(K):
                    pos = kk - half_k
                    if pos < 0:
                        src = x[:, :d + pos]
                        dst = conv_out[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        dst = conv_out[:, :-pos, f]
                    else:
                        src = x
                        dst = conv_out[:, :, f]
                    dst += src * w[kk]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = relu_out.mean(axis=1)  # (b, F)
            # Dense
            logits = pooled @ dense_W + dense_b  # (b, C)

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backward dense
            grad_dense_W = pooled.T @ grad_logits + L2 * dense_W
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_W.T  # (b, F)

            # Backward pooling (average)
            grad_relu = grad_pooled[:, None, :] / d  # (b, 1, F) broadcast to (b, d, F)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward convolution
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for f in range(F):
                for kk in range(K):
                    pos = kk - half_k
                    if pos < 0:
                        src = x[:, :d + pos]
                        g = grad_conv[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        g = grad_conv[:, :-pos, f]
                    else:
                        src = x
                        g = grad_conv[:, :, f]
                    grad_conv_W[f, kk] = (src * g).sum() + L2 * conv_W[f, kk]

            grads = [grad_conv_W, grad_conv_b, grad_dense_W, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_W.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weight format: int32 magic(0x434E4E31), d, F, K, C; float32 conv_W[F][K], conv_b[F], dense_W[F][C], dense_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *dense_W = p; p += F * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *inp_f = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        for (int j = 0; j < d; j++) inp_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution with padding='same'
        int half_k = K / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src_idx = t + kk - half_k;
                    if (src_idx >= 0 && src_idx < d) sum += inp_f[src_idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits); free(inp_f);
    if (x) free(x);
    free(hd);
    return 0;
}
```