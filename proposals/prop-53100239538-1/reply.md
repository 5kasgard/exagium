```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids. A small 1D CNN with 16 filters of kernel size 5 and global average pooling can capture these local interactions non-linearly, while a linear model cannot. With ~5k FLOPs per item, inference cost stays low. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x434E4E31, d, F, K, C; float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
WD = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 16
KERNEL = 5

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, d)
    n = Xf.shape[0]

    # He init for conv
    std = math.sqrt(2.0 / KERNEL)
    conv_w = rng.normal(0, std, (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Linear init
    std2 = math.sqrt(2.0 / FILTERS)
    lin_w = rng.normal(0, std2, (FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]           # (b, d)
            yy = y[idx]           # (b,)

            # Forward
            # Conv + ReLU
            conv_out = np.zeros((len(idx), FILTERS, out_len), np.float32)
            for f in range(FILTERS):
                for p in range(out_len):
                    conv_out[:, f, p] = np.dot(x[:, p:p+KERNEL], conv_w[f]) + conv_b[f]
            relu = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = relu.mean(axis=2)  # (b, F)
            # Linear
            logits = pooled @ lin_w + lin_b  # (b, C)
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)  # (b, C)

            # Backward linear
            grad_lin_w = pooled.T @ grad_logits + WD * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T  # (b, F)

            # Backward pooling (average)
            grad_relu = grad_pooled[:, :, None] / out_len  # (b, F, 1) broadcast to (b, F, out_len)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                grad_conv_b[f] = grad_conv[:, f].sum()
                for p in range(out_len):
                    grad_conv_w[f] += (x[:, p:p+KERNEL].T @ grad_conv[:, f, p])

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN with global average pooling. Input: 64 bytes. Output: 1 byte class. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || d < K) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - K + 1;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * out_len);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1, 1]
        for (int j = 0; j < d; j++) input_f[j] = (xi[j] - 127.5f) / 127.5f;
        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < out_len; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += input_f[p + kk] * w[kk];
                conv_out[f * out_len + p] = sum > 0 ? sum : 0;
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[f * out_len + p];
            pooled[f] = sum / out_len;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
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