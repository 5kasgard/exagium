```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 3, global average pooling, dense to 2 classes).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture; a width-3 convolution sees neighborhoods, and global pooling gives translation invariance. The model has ~50 parameters, so it trains fast and infers in ~2k FLOPs/item.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→8, kernel=3, pad=1) → ReLU → GlobalAvgPool → Dense(8→2).
Exported weights (float32): magic 0x434E4E31, d, num_filters, kernel_size, C;
mean[d], std[d], conv_w[num_filters][kernel_size], conv_b[num_filters], dense_w[num_filters][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3
PAD = KERNEL_SIZE // 2
MAGIC = 0x434E4E31  # 'CNN1'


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
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score statistics on full training set
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, kernel_size)
    fan_in = KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # Dense weights: (num_filters, C)
    fan_in2 = NUM_FILTERS
    dense_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in2)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):  # Xb: (batch, d) normalized
        # Conv1d with padding=1
        batch = Xb.shape[0]
        Xp = np.pad(Xb, ((0, 0), (PAD, PAD)), mode='constant')  # (batch, d+2)
        # im2col
        col = np.lib.stride_tricks.sliding_window_view(Xp, KERNEL_SIZE, axis=1)  # (batch, d, kernel_size)
        # (batch, d, kernel_size) @ (num_filters, kernel_size).T -> (batch, d, num_filters)
        conv_out = np.einsum('bdk,fk->bdf', col, conv_w) + conv_b
        relu_out = np.maximum(conv_out, 0.0)
        pooled = relu_out.mean(axis=1)  # (batch, num_filters)
        logits = pooled @ dense_w + dense_b  # (batch, C)
        return logits, pooled, relu_out, col

    def loss_grad(logits, yb):
        # Softmax cross-entropy gradient
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        return probs / batch  # (batch, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, pooled, relu_out, col = forward(Xb)
            dlogits = loss_grad(logits, yb).astype(np.float32)

            # Dense grads
            ddense_w = pooled.T @ dlogits + L2 * dense_w
            ddense_b = dlogits.sum(axis=0)
            dpooled = dlogits @ dense_w.T  # (batch, num_filters)

            # ReLU grad
            drelu = dpooled[:, :, None] * (relu_out > 0)  # (batch, num_filters, d)

            # Conv grads
            # dconv_w[f, k] = sum_batch,d col[b, d, k] * drelu[b, f, d]
            dconv_w = np.einsum('bdk,bfd->fk', col, drelu) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0, 2))

            grads = [dconv_w.astype(np.float32), dconv_b.astype(np.float32),
                     ddense_w.astype(np.float32), ddense_b.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    out = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int pad = kernel_size / 2;
    long expected = 20L + (long)d * 2 * 4 + (long)num_filters * kernel_size * 4 +
                    (long)num_filters * 4 + (long)num_filters * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)num_filters * kernel_size;
    const float *dense_w = conv_b + num_filters;
    const float *dense_b = dense_w + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * num_filters);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d with padding=1
        for (int f = 0; f < num_filters; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * conv_w[f * kernel_size + kk];
                }
                conv_out[f * d + j] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            pooled[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```