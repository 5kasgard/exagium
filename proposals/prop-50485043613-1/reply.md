```hypothesis
The anomalies (spike, level shift, frequency change) are temporal patterns that a linear per-position model cannot fully capture. A tiny 1D CNN (8 filters, kernel=3, ReLU, global average pooling, linear head) can learn local pattern detectors for spikes and frequency shifts while keeping inference cost ~2k FLOPs/item. If dev accuracy does not beat label-linear, the anomalies are not more separable by local convolutions than by per-position linear weights.
```

```python
"""CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> 1D conv (8 filters, kernel=3, pad=1) -> ReLU -> global avg pool -> linear (2 classes).
Exported as float32: magic 0x434E4E31, d, num_filters, kernel_size, C; mean[d], std[d], conv_W[num_filters,kernel_size], conv_b[num_filters], lin_W[num_filters,C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 8
KERNEL_SIZE = 3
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # init conv weights
    fan_in = KERNEL_SIZE
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # init linear weights
    fan_in_lin = NUM_FILTERS
    lin_W = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # precompute padded indices for convolution with padding=1
    # we'll implement convolution via sliding window for each batch
    pad_left = (KERNEL_SIZE - 1) // 2
    pad_right = KERNEL_SIZE - 1 - pad_left
    # padded Z: (n, d + pad_left + pad_right)
    Zpad = np.pad(Z, ((0,0), (pad_left, pad_right)), mode='constant')

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Zpad[idx]  # (b, d+2)
            yy = y[idx]
            b = z.shape[0]

            # forward conv: (b, NUM_FILTERS, d)
            conv_out = np.zeros((b, NUM_FILTERS, d), np.float32)
            for f in range(NUM_FILTERS):
                w = conv_W[f]
                for k in range(KERNEL_SIZE):
                    conv_out[:, f, :] += z[:, k:k+d] * w[k]
            conv_out += conv_b.reshape(1, -1, 1)
            relu = np.maximum(conv_out, 0)

            # global average pool
            pool = relu.mean(axis=2)  # (b, NUM_FILTERS)

            # linear
            logits = pool @ lin_W + lin_b  # (b, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backward linear
            grad_lin_W = pool.T @ grad_logits + L2 * lin_W
            grad_lin_b = grad_logits.sum(axis=0)

            # backward pool
            grad_pool = grad_logits @ lin_W.T  # (b, NUM_FILTERS)

            # backward relu
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (b, NUM_FILTERS, d)

            # backward conv
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = grad_relu.sum(axis=(0,2))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_W[f, k] = (grad_relu[:, f, :] * z[:, k:k+d]).sum() + L2 * conv_W[f, k]

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    blob = header
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += conv_W.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += lin_W.astype("<f4").tobytes()
    blob += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: int32 magic(0x434E4E31), d, num_filters, kernel_size, C;
 * float32 mean[d], std[d], conv_W[num_filters*kernel_size], conv_b[num_filters],
 * lin_W[num_filters*C], lin_b[C]. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || kernel_size != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = 2L*d + (long)num_filters*kernel_size + num_filters + (long)num_filters*C + C;
    long expected_bytes = 20 + 4L * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *fp = (const float *)(hd + 5);
    const float *mean = fp; fp += d;
    const float *std  = fp; fp += d;
    const float *conv_W = fp; fp += (long)num_filters * kernel_size;
    const float *conv_b = fp; fp += num_filters;
    const float *lin_W = fp; fp += (long)num_filters * C;
    const float *lin_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU + accumulate for global avg pool
        int pad = (kernel_size - 1) / 2;
        for (int f = 0; f < num_filters; f++) pool[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < num_filters; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) acc += norm[idx] * conv_W[f * kernel_size + kk];
                }
                if (acc > 0.0f) pool[f] += acc;
            }
        }
        for (int f = 0; f < num_filters; f++) pool[f] /= d;

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < num_filters; f++) acc += pool[f] * lin_W[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```