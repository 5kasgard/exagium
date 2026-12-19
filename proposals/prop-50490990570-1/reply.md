```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3) with per-position input normalization, global average pooling, and a linear output. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture translation-invariantly. This should beat the fully-connected linear baseline on accuracy while adding only ~180 float32 weights, keeping inference cost extremely low. If dev accuracy does not exceed label-linear, the family is not justified.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-normalization -> Conv1D(8 filters, kernel=3, ReLU) -> GlobalAvgPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3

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
    assert d == 64 and KERNEL_SIZE <= d and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # parameters
    # conv: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # linear: (NUM_FILTERS, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward
            # conv valid: output length d - KERNEL_SIZE + 1
            B = x.shape[0]
            conv_out = np.zeros((B, NUM_FILTERS, d - KERNEL_SIZE + 1), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, f, :] += x[:, k:k + conv_out.shape[2]] * W_conv[f, k]
            conv_out += b_conv.reshape(1, -1, 1)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=2)          # (B, NUM_FILTERS)
            logits = pool @ W_lin + b_lin     # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B           # (B, C)

            # backward linear
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T  # (B, NUM_FILTERS)

            # backward pool (average)
            grad_relu = grad_pool[:, :, None] / relu.shape[2]  # (B, NUM_FILTERS, L)

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 2))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = (grad_conv[:, f, :] * x[:, k:k + conv_out.shape[2]]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    # mean[d], std[d], W_conv[num_filters*kernel_size], b_conv[num_filters], W_lin[num_filters*C], b_lin[C]
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad architecture params\n"); return 3; }
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W_conv = p; p += (long)F * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += (long)F * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * W_conv[f * K + kk];
                conv_out[f * L + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < L; t++) sum += conv_out[f * L + t];
            pool[f] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```