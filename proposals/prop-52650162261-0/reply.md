```hypothesis
Family: label-cnn1d (1D convolutional net with 8 filters, kernel 3, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small CNN can detect better than per-byte logistic regression. The model has ~180 params, so inference is fast.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1, 8, kernel=3, stride=1, padding=0) -> ReLU -> GlobalMaxPool -> Linear(8, 2).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1')
  int32  input_dim (64), kernel_size (3), num_filters (8), num_classes (2)
  float32 mean[input_dim], std[input_dim]
  float32 conv_w[num_filters][kernel_size], conv_b[num_filters]
  float32 lin_w[num_filters][num_classes], lin_b[num_classes]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1'
KERNEL_SIZE = 3
NUM_FILTERS = 8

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL_SIZE == 3

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, 64)
    X_norm = X_norm[:, None, :]  # (n, 1, 64)

    # parameters
    fan_in = KERNEL_SIZE
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (NUM_FILTERS, 1, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # sliding window view for conv
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(X_norm, window_shape=KERNEL_SIZE, axis=2)  # (n, 1, 62, 3)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = windows[idx]          # (b, 1, 62, 3)
            yy = y[idx]               # (b,)
            b = len(yy)

            # forward
            conv_out = np.einsum('boij,foj->boi', x, conv_w) + conv_b[:, None]  # (b, 8, 62)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=2)                                     # (b, 8)
            logits = pool_out @ lin_w + lin_b                                   # (b, 2)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                                                 # (b, 2)

            # linear grads
            dlin_w = pool_out.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)

            # pool grad (max pool: route gradient to max positions)
            dpool = dlogits @ lin_w.T                                           # (b, 8)
            # find max indices per filter per sample
            max_idx = relu_out.argmax(axis=2)                                   # (b, 8)
            drelu = np.zeros_like(relu_out)
            drelu[np.arange(b)[:, None], np.arange(NUM_FILTERS), max_idx] = dpool

            # relu grad
            dconv_out = drelu * (conv_out > 0)

            # conv grads
            dconv_w = np.einsum('boi,boij->foj', dconv_out, x) / b + L2 * conv_w
            dconv_b = dconv_out.sum(axis=(0, 2)) / b

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, KERNEL_SIZE, NUM_FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.reshape(-1).astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.reshape(-1).astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "bad architecture params\n"); return 3; }
    long expected = 20L + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float norm[64];
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        float pool_max[8];
        for (int f = 0; f < F; f++) pool_max[f] = -1e30f;

        for (int t = 0; t <= d - K; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                const float *w = conv_w + f * K;
                for (int kk = 0; kk < K; kk++) sum += norm[t + kk] * w[kk];
                if (sum > 0 && sum > pool_max[f]) pool_max[f] = sum;
            }
        }

        float logits[2] = {lin_b[0], lin_b[1]};
        for (int f = 0; f < F; f++) {
            const float *w = lin_w + f * C;
            logits[0] += pool_max[f] * w[0];
            logits[1] += pool_max[f] * w[1];
        }

        best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```