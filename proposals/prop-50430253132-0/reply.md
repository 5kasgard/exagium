```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 3, global max-pool, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. The model has ~100 parameters, so it trains fast and infers with minimal overhead. If dev accuracy does not beat label-linear, the anomalies are not local or the CNN capacity is insufficient.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16, kernel=3, pad=same) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported as float32: magic, config, mean[64], std[64], conv_w[3,16], conv_b[16], lin_w[16,2], lin_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 16, 3
MAGIC = 0x434E4E31  # 'CNN1' little-endian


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
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position normalization (ordinal)
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, 64)

    # split last 20% for validation (not used for training, but we could tune; we just train on all)
    # train on all data
    X_train, y_train = X_norm, y

    # initialize weights
    # conv: (kernel_size, num_filters)
    conv_w = (rng.uniform(-1, 1, (KERNEL_SIZE, NUM_FILTERS)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # linear: (num_filters, 2)
    lin_w = (rng.uniform(-1, 1, (NUM_FILTERS, 2)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    lin_b = np.zeros(2, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_train[idx].astype(np.float32)  # (B, 64)
            yy = y_train[idx]
            B = len(idx)

            # forward
            # pad same: pad 1 on left and right
            x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (B, 66)
            # patches: (B, 64, 3)
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)
            # conv: (B, 64, 16)
            conv_out = np.einsum('btk,kf->btf', patches, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # global max pool: (B, 16)
            pool_out = np.max(relu_out, axis=1)
            # linear: (B, 2)
            logits = pool_out @ lin_w + lin_b

            # softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, 2)

            # backward linear
            d_lin_w = pool_out.T @ dlogits + L2 * lin_w
            d_lin_b = np.sum(dlogits, axis=0)
            d_pool = dlogits @ lin_w.T  # (B, 16)

            # backward max pool: scatter to max positions
            d_relu = np.zeros_like(relu_out)
            max_indices = np.argmax(relu_out, axis=1)  # (B, 16)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    t_max = max_indices[b, f]
                    d_relu[b, t_max, f] = d_pool[b, f]

            # backward ReLU
            d_conv = d_relu * (conv_out > 0)

            # backward conv
            d_conv_w = np.einsum('btk,btf->kf', patches, d_conv) / B + L2 * conv_w
            d_conv_b = np.sum(d_conv, axis=(0, 1)) / B

            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    conv_w32 = conv_w.astype(np.float32)
    conv_b32 = conv_b.astype(np.float32)
    lin_w32 = lin_w.astype(np.float32)
    lin_b32 = lin_b.astype(np.float32)

    # compute expected size for validation
    expected = (4 +  # magic
                4 * 4 +  # d, num_filters, kernel_size, num_classes
                64 * 4 + 64 * 4 +  # mean, std
                KERNEL_SIZE * NUM_FILTERS * 4 + NUM_FILTERS * 4 +  # conv_w, conv_b
                NUM_FILTERS * 2 * 4 + 2 * 4)  # lin_w, lin_b

    out = bytearray()
    out += struct.pack("<I", MAGIC)
    out += struct.pack("<4i", d, NUM_FILTERS, KERNEL_SIZE, 2)
    out += mean32.tobytes()
    out += std32.tobytes()
    out += conv_w32.tobytes()
    out += conv_b32.tobytes()
    out += lin_w32.tobytes()
    out += lin_b32.tobytes()

    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)hd[1], num_filters = (int32_t)hd[2], kernel_size = (int32_t)hd[3], num_classes = (int32_t)hd[4];
    if (d != 64 || num_classes != 2 || kernel_size != 3) { fprintf(stderr, "unexpected config\n"); return 3; }

    // pointer arithmetic
    float *ptr = (float *)(hd + 5);  // after 5 uint32 = 20 bytes
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += kernel_size * num_filters;
    float *conv_b = ptr; ptr += num_filters;
    float *lin_w = ptr; ptr += num_filters * num_classes;
    float *lin_b = ptr; ptr += num_classes;

    // validate total size
    long expected = 20 + (long)(d + d + kernel_size * num_filters + num_filters + num_filters * num_classes + num_classes) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(64 * num_filters * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding same (kernel_size=3, pad 1 each side)
        for (int f = 0; f < num_filters; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - 1;  // -1, 0, 1
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * conv_w[kk * num_filters + f];
                    }
                }
                // ReLU
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val;
        }

        // linear
        for (int c = 0; c < num_classes; c++) {
            logits[c] = lin_b[c];
            for (int f = 0; f < num_filters; f++) {
                logits[c] += pool_out[f] * lin_w[f * num_classes + c];
            }
        }

        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```