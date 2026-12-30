```hypothesis
Family: label-cnn1d (1D convolutional network with 8 filters of kernel 5, ReLU, global average pooling, linear output).
Why: The data are 1D time series (noisy sinusoids) where anomalies manifest as local (spike) or global (level shift, frequency change) deviations. A small CNN can learn translation-invariant detectors for these patterns, capturing non-linear interactions that linear models miss. With only ~66 learned parameters plus per-position normalization, it should be fast and accurate.
Failure mode: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the added complexity is not justified.
```
```python
"""1D CNN family for fixed-size byte sequences: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> 1D conv (8 filters, kernel 5, stride 1, valid) -> ReLU -> global avg pool -> linear (2 classes).
Exported as float32: magic 0x434E4E31, num_filters, kernel_size, num_classes; mean[64], std[64]; conv_w[F][K], conv_b[F]; lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
NUM_FILTERS = 8
KERNEL_SIZE = 5
LR = 3e-3
L2 = 1e-4
BATCH = 64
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization statistics
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    rng = np.random.default_rng(SEED)
    F, K = NUM_FILTERS, KERNEL_SIZE
    # He initialization for conv
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear layer (from pooled features to classes)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute output length after valid convolution
    L = d - K + 1  # 60

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward pass
            # Conv: (B, L, F)
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                conv_out[:, :, f] = conv_b[f]
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+L] * conv_w[f, k]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (B, F)
            pool = relu_out.mean(axis=1)
            # Linear
            logits = pool @ lin_w + lin_b  # (B, C)

            # Softmax cross-entropy loss and gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, C)

            # Backprop
            # Linear gradients
            dlin_w = pool.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            # Pool gradients
            dpool = dlogits @ lin_w.T  # (B, F)
            # ReLU + pooling gradients
            drelu = (dpool[:, None, :] / L) * (relu_out > 0)  # (B, L, F)
            # Conv gradients
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(F):
                dconv_b[f] = drelu[:, :, f].sum()
                for k in range(K):
                    dconv_w[f, k] = (x[:, k:k+L] * drelu[:, :, f]).sum() + L2 * conv_w[f, k]

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Serialize weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<4i", magic, F, K, C)
    body = header
    body += mu.astype("<f4").tobytes()
    body += sd.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)


if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3];
    if (F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int d = 64;  // fixed by task
    int L = d - K + 1;  // 60
    long expected = 16L + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            const float *wf = conv_w + (long)f * K;
            for (int p = 0; p < L; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[p + kk] * wf[kk];
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < L; p++) sum += conv_out[p * F + f];
            pool[f] = sum / L;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[(long)f * C + c];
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