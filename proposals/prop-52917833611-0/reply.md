```hypothesis
The tinyconv family uses a 1D convolution (16 filters, kernel 3) + global average pooling + linear classifier.
It captures local anomalies (spikes, frequency shifts) that per-position linear models miss, while staying tiny (~50k params).
If dev accuracy ≤ 0.97, the added complexity is not justified.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 16           # number of filters
KERNEL = 3       # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    n = X_bytes.shape[0]

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X[:, :, None]  # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), size=(K, KERNEL)).astype(np.float32)
    b_conv = np.zeros(K, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    out_len = d - KERNEL + 1

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]          # (B, d, 1)
            y_batch = y[idx]          # (B,)
            B = X_batch.shape[0]

            # Forward: convolution
            conv_out = np.zeros((B, out_len, K), dtype=np.float32)
            for k in range(K):
                w = W_conv[k]
                for i in range(out_len):
                    conv_out[:, i, k] = np.dot(X_batch[:, i:i+KERNEL, 0], w) + b_conv[k]
            # ReLU
            conv_out = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = conv_out.mean(axis=1)  # (B, K)
            # Linear
            logits = pooled @ W_lin + b_lin  # (B, C)

            # Loss gradient (softmax cross-entropy)
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T  # (B, K)

            # Backprop pooling (average)
            grad_conv_out = grad_pooled[:, None, :] / out_len  # (B, 1, K)
            # Backprop ReLU
            grad_conv_out *= (conv_out > 0)

            # Backprop convolution
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                for i in range(out_len):
                    g = grad_conv_out[:, i, k]  # (B,)
                    X_slice = X_batch[:, i:i+KERNEL, 0]  # (B, KERNEL)
                    grad_W_conv[k] += (g[:, None] * X_slice).sum(axis=0)
                    grad_b_conv[k] += g.sum()
                grad_W_conv[k] += L2 * W_conv[k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x414E4F43  # "ANOC"
    out = struct.pack("<5i", magic, d, K, KERNEL, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || KERNEL != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)K * KERNEL * 4 + (long)K * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * KERNEL;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    int out_len = d - KERNEL + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + accumulate for pooling
        for (int f = 0; f < K; f++) pooled[f] = 0.0f;
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < K; f++) {
                float acc = b_conv[f];
                const float *w = W_conv + f * KERNEL;
                for (int jj = 0; jj < KERNEL; jj++) {
                    acc += input[p + jj] * w[jj];
                }
                if (acc > 0.0f) pooled[f] += acc;
            }
        }
        for (int f = 0; f < K; f++) pooled[f] /= out_len;

        // Linear layer
        for (int c = 0; c < C; c++) {
            scores[c] = b_lin[c];
            for (int f = 0; f < K; f++) {
                scores[c] += pooled[f] * W_lin[f * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```