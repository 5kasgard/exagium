```hypothesis
Family: label-cnn1d – a 1D convolutional network (16 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well; a small CNN with shared weights detects such patterns efficiently.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 pp, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score → Conv1D(16 filters, kernel=5, padding='same', ReLU)
→ GlobalAvgPool → Linear(16→2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), d, n_filters, kernel, C
  float32 mean[d], std[d]
  float32 conv_w[n_filters][kernel], conv_b[n_filters]
  float32 lin_w[n_filters][C], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

N_FILTERS = 16
KERNEL = 5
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # Parameters
    # Conv: (n_filters, kernel)
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # Linear: (n_filters, C)
    lin_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    pad = KERNEL // 2
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, d, n_filters)
            conv_out = np.zeros((B, d, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                w = conv_w[f]        # (kernel,)
                for t in range(d):
                    # input slice with zero padding
                    total = conv_b[f]
                    for k in range(KERNEL):
                        pos = t + k - pad
                        if 0 <= pos < d:
                            total += x[:, pos] * w[k]
                    conv_out[:, t, f] = total
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pooling
            pool_out = relu_out.mean(axis=1)   # (B, n_filters)
            # Linear
            logits = pool_out @ lin_w + lin_b  # (B, C)

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T   # (B, n_filters)

            # Backward pooling (average over time)
            grad_relu = grad_pool[:, None, :] / d  # (B, 1, n_filters) broadcast to (B, d, n_filters)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(KERNEL):
                    pos_slice = slice(max(0, -k + pad), min(d, d - k + pad))
                    # x[:, pos] * grad_conv[:, t, f] where t = pos + k - pad
                    # We accumulate over t (which is pos + k - pad)
                    # For each t, the weight w[k] is multiplied by x[:, t - k + pad]
                    # So grad_w[k] += sum_{t} x[:, t - k + pad] * grad_conv[:, t, f]
                    # Let p = t - k + pad => t = p + k - pad
                    # p ranges where 0 <= p < d and 0 <= t < d
                    p_start = max(0, pad - k)
                    p_end = min(d, d + pad - k)
                    if p_start < p_end:
                        grad_conv_w[f, k] = np.sum(x[:, p_start:p_end] * grad_conv[:, p_start + k - pad:p_end + k - pad, f])
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, n_filters, kernel, C
    header = struct.pack("<5i", 0x434E4E31, d, N_FILTERS, KERNEL, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class (argmax).
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d, n_filters, kernel, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[n_filters][kernel], conv_b[n_filters]
 *   float32 lin_w[n_filters][C], lin_b[C]
 */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], C = hd[4];
    if (d <= 0 || n_filters <= 0 || kernel <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = kernel / 2;

    // Expected size: header(20) + mean[d] + std[d] + conv_w[n_filters*kernel] + conv_b[n_filters] + lin_w[n_filters*C] + lin_b[C]
    long expected = 20 + (long)d * 2 * 4 + (long)n_filters * kernel * 4 + (long)n_filters * 4 + (long)n_filters * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)n_filters * kernel;
    const float *lin_w = conv_b + n_filters;
    const float *lin_b = lin_w + (long)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * n_filters);
    float *pool_out = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + (long)f * kernel;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) {
                    int pos_in = t + kk - pad;
                    if (pos_in >= 0 && pos_in < d) {
                        sum += x_norm[pos_in] * w[kk];
                    }
                }
                conv_out[(long)t * n_filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                sum += conv_out[(long)t * n_filters + f];
            }
            pool_out[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pool_out[f] * lin_w[(long)f * C + c];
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

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```