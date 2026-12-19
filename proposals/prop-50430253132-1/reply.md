```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-sample model cannot capture. A 1D conv layer with kernel 5 detects these patterns; global average pooling aggregates over time; a linear classifier decides. The model has ~200 parameters, trains in seconds, and inference is ~5000 multiply-adds per window.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute), the added complexity is not justified.
```

```python
"""label-tcn1: tiny 1D temporal convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (d bytes) -> per-position z-score -> zero-pad 2 -> Conv1D(16 filters, kernel 5, stride 1) -> ReLU
-> global average pooling -> Dense(2) -> softmax. Trained with Adam, L2 1e-4, batch 64, 100 epochs, seed 1.
Weights format: magic 0x54434E31, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 100
FILTERS, KERNEL = 16, 5
PAD = KERNEL // 2
MAGIC = 0x54434E31  # "TCN1"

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # Model parameters
    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute padded patches for all samples (constant during training)
    X_pad = np.pad(X, ((0, 0), (PAD, PAD)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(X_pad, (KERNEL,), axis=1)  # (n, d, KERNEL)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_pat = patches[idx]          # (b, d, K)
            yy = y[idx]                   # (b,)
            b = len(yy)

            # Forward
            conv_out = np.einsum('bdk,fk->bdf', x_pat, conv_w) + conv_b  # (b, d, F)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)      # (b, F)
            logits = pool @ dense_w + dense_b  # (b, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b  # (b, C)

            # Backward dense
            d_dense_w = pool.T @ dlogits + L2 * dense_w
            d_dense_b = dlogits.sum(axis=0)
            d_pool = dlogits @ dense_w.T  # (b, F)

            # Backward pool (global average)
            d_relu = d_pool[:, None, :] / d  # (b, 1, F) -> broadcast to (b, d, F)

            # Backward ReLU
            d_conv = d_relu * (conv_out > 0)

            # Backward conv
            d_conv_w = np.einsum('bdf,bdk->fk', d_conv, x_pat) + L2 * conv_w
            d_conv_b = d_conv.sum(axis=(0, 1))

            grads = [d_conv_w, d_conv_b, d_dense_w, d_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    header = struct.pack("<5i", MAGIC, d, C, FILTERS, KERNEL)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized samples). Output record: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *padded = malloc((d + 2*PAD) * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            padded[PAD + j] = (v - mean[j]) / std[j];
        }
        for (int j = 0; j < PAD; j++) padded[j] = 0.0f;
        for (int j = 0; j < PAD; j++) padded[d + PAD + j] = 0.0f;

        // Conv + ReLU + accumulate for global average pool
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * conv_w[f * K + kk];
                }
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= d;

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```