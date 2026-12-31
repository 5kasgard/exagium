```hypothesis
Family: label-cnn1d — a tiny 1D CNN with per-position standardization, 16 filters of width 5, ReLU, global average pooling, and a linear head.  
Why: The data are 64-sample quantized sinusoids; anomalies are local (spike, level shift) or global (frequency change). A small CNN captures local shape and frequency cues better than a per-position linear model, while staying extremely lightweight (≈130 parameters).  
Failure signal: If dev accuracy does not exceed label-linear (≈90%+) or inference cost exceeds ~5k instructions/item, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position standardization -> Conv1D(16 filters, kernel=5, padding='same') -> ReLU -> GlobalAvgPool -> Linear(2).
Weights layout (little-endian):
  magic=0x434E4E31, d, H, K, C
  mean[d], std[d] (float32)
  conv_w[H][K], conv_b[H] (float32)
  fc_w[H][C], fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

H = 16          # number of filters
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position standardization (float32)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std   # (n, d)

    # Initialize parameters
    # conv: (H, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (H, K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # fc: (H, C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    # Precompute padded indices for 'same' convolution
    pad = K // 2
    idx = np.arange(d)[:, None] + np.arange(K)[None, :] - pad  # (d, K)
    idx = np.clip(idx, 0, d - 1)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            x = X[batch_idx]          # (b, d)
            yy = y[batch_idx]

            # Forward
            # Conv: (b, d, K) -> (b, d, H)
            x_pad = x[:, idx]                     # (b, d, K)
            h = np.einsum('bdk,hk->bdh', x_pad, conv_w) + conv_b  # (b, d, H)
            h_relu = np.maximum(h, 0)
            # Global average pooling over d
            pool = h_relu.mean(axis=1)            # (b, H)
            logits = pool @ fc_w + fc_b           # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)                      # (b, C)

            # Backward
            # fc
            grad_fc_w = pool.T @ probs + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)
            # pool
            grad_pool = probs @ fc_w.T            # (b, H)
            # ReLU
            grad_h = grad_pool[:, None, :] * (h > 0)  # (b, d, H)
            # Conv
            grad_conv_w = np.einsum('bdk,bdh->hk', x_pad, grad_h) + L2 * conv_w
            grad_conv_b = grad_h.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, K, C
    header = struct.pack("<5i", 0x434E4E31, d, H, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1). */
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
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K % 2 == 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (long)H * K;
    const float *conv_b = ptr; ptr += H;
    const float *fc_w   = ptr; ptr += (long)H * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((long)d * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D 'same' with ReLU
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + (long)h * K;
            float b = conv_b[h];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    sum += in_f[idx] * w[kk];
                }
                conv_out[(long)j * H + h] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * H + h];
            pool[h] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) sum += pool[h] * fc_w[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```