```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoidal windows. A tiny 1D CNN (kernel=3, 8 filters, global max pooling, dense to 2 classes) captures these local deviations better than a linear per-byte model while adding only ~178 parameters. If dev accuracy does not exceed label-linear by at least 1%, the CNN's inductive bias is insufficient for this quantization level.
```

```python
"""1D CNN family for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, pad=1) -> ReLU -> global max pool -> dense(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNEL_SIZE, NUM_FILTERS = 3, 8
MAGIC = 0x434E4E31  # "CNN1"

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)

    # parameters
    # conv: (NUM_FILTERS, KERNEL_SIZE)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # dense: (NUM_FILTERS, C)
    dense_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = KERNEL_SIZE // 2  # 1
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)
            b = x.shape[0]

            # pad
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')  # (b, d+2)

            # conv forward
            h = np.zeros((b, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    h[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
                h[:, :, f] += conv_b[f]
            a = np.maximum(h, 0)  # ReLU

            # global max pool
            max_vals = a.max(axis=1)          # (b, NUM_FILTERS)
            max_pos = a.argmax(axis=1)        # (b, NUM_FILTERS)

            # dense forward
            z = max_vals @ dense_w + dense_b  # (b, C)
            z = z - z.max(axis=1, keepdims=True)
            exp_z = np.exp(z)
            p = exp_z / exp_z.sum(axis=1, keepdims=True)

            # loss gradient
            g = p.copy()
            g[np.arange(b), yy] -= 1.0
            g /= b

            # dense backward
            grad_dense_w = max_vals.T @ g + L2 * dense_w
            grad_dense_b = g.sum(axis=0)
            grad_max = g @ dense_w.T  # (b, NUM_FILTERS)

            # max pool backward
            grad_a = np.zeros_like(a)
            for f in range(NUM_FILTERS):
                grad_a[np.arange(b), max_pos[:, f], f] = grad_max[:, f]

            # ReLU backward
            grad_h = grad_a * (h > 0)

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.sum(grad_h[:, :, f] * x_pad[:, k:k+d]) + L2 * conv_w[f, k]
                grad_conv_b[f] = np.sum(grad_h[:, :, f])

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # header: magic, d, kernel_size, num_filters, C
    header = struct.pack("<5i", MAGIC, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (
        mean.tobytes() + std.tobytes() +
        conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)(d*2 + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *padded = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *max_vals = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // pad with zeros (pad=1 on each side)
        padded[0] = 0.0f;
        memcpy(padded + 1, x_norm, d * sizeof(float));
        padded[d + 1] = 0.0f;

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float bias = conv_b[f];
            float maxv = -INFINITY;
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * kw[kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = val;
                if (val > maxv) maxv = val;
            }
            max_vals[f] = maxv;
        }

        // dense
        float scores[2] = {dense_b[0], dense_b[1]};
        for (int f = 0; f < F; f++) {
            float mv = max_vals[f];
            scores[0] += mv * dense_w[f * C + 0];
            scores[1] += mv * dense_w[f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```