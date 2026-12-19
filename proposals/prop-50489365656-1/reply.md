```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture better than per-position logistic regression. A tiny CNN (8 filters, kernel 3) adds only ~100 parameters and few hundred FLOPs/item, so it should beat label-linear accuracy at similar CPU cost.
Failure signal: Dev accuracy ≤ label-linear (i.e., no gain from local temporal modeling).
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, pad=same) -> ReLU -> GlobalAvgPool -> Dense(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian): magic(0x434E4E31), d, K, kernel, C; float32 mean[d], std[d], conv_w[K*kernel], conv_b[K], dense_w[K*C], dense_b[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
K, KERNEL = 8, 3          # 8 filters, kernel size 3
PAD = KERNEL // 2         # same padding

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and KERNEL == 3

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32) + 1e-6
    Xn = ((X - mean) / std).astype(np.float32)          # (n, d)

    # init weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (K, KERNEL)).astype(np.float32))
    conv_b = np.zeros(K, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32))
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) * steps_per_epoch
    t = 0

    # training loop
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                     # (b, d)
            yy = y[idx]

            # forward
            # conv1d same padding with zeros
            b = x.shape[0]
            conv_out = np.zeros((b, d, K), np.float32)
            for k in range(K):
                w = conv_w[k]
                for i in range(d):
                    val = conv_b[k]
                    for ki in range(KERNEL):
                        pos = i + ki - PAD
                        if 0 <= pos < d:
                            val += x[:, pos] * w[ki]
                    conv_out[:, i, k] = val
            relu = np.maximum(conv_out, 0)
            pooled = relu.mean(axis=1)                 # (b, K)
            logits = pooled @ dense_w + dense_b        # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                    # (b, C)

            # backward
            grad_dense_w = pooled.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_w.T      # (b, K)
            grad_relu = grad_pooled[:, None, :] / d    # (b, 1, K) broadcast over time
            grad_relu = grad_relu * (relu > 0)         # (b, d, K)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                grad_conv_b[k] = grad_relu[:, :, k].sum()
                for ki in range(KERNEL):
                    pos_slice = slice(max(0, -ki + PAD), min(d, d - ki + PAD))
                    x_slice = slice(max(0, ki - PAD), min(d, d + ki - PAD))
                    grad_conv_w[k, ki] = (x[:, pos_slice] * grad_relu[x_slice, k]).sum()

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, K, KERNEL, C)
    blob = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    int d = hd[1], K = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20L + 4L * (2L * d + K * KERNEL + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + K * KERNEL;
    const float *dense_w = conv_b + K;
    const float *dense_b = dense_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = KERNEL / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d same padding (zero pad)
        for (int f = 0; f < K; f++) {
            for (int j = 0; j < d; j++) {
                float val = conv_b[f];
                for (int ki = 0; ki < KERNEL; ki++) {
                    int pos = j + ki - pad;
                    if (pos >= 0 && pos < d) val += xn[pos] * conv_w[f * KERNEL + ki];
                }
                conv_out[j * K + f] = val > 0 ? val : 0;  // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * K + f];
            pooled[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float val = dense_b[c];
            for (int f = 0; f < K; f++) val += pooled[f] * dense_w[f * C + c];
            logits[c] = val;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```