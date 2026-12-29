```hypothesis
Family: label-conv1d. A tiny 1D CNN with per-position z-scoring, 8 filters of kernel size 3, ReLU, global max pooling, and a linear classifier. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions detect better than a linear model. If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-4
SEED = 123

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
    assert d == 64
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring on entire training set
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (N, d)

    N = X.shape[0]
    F = NUM_FILTERS
    K = KERNEL_SIZE
    pad = K // 2

    # Initialize parameters
    W1 = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            # Forward
            padded = np.pad(x, ((0,0),(pad,pad)), mode='constant')
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += padded[:, k:k+d] * W1[f, k]
                conv_out[:, :, f] += b1[f]
            relu_out = np.maximum(conv_out, 0)
            pooled = np.max(relu_out, axis=1)
            argmax_idx = np.argmax(relu_out, axis=1)
            scores = pooled @ W2.T + b2
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Loss gradient
            d_scores = probs.copy()
            d_scores[np.arange(B), yy] -= 1.0
            d_scores /= B

            # Backward
            d_W2 = d_scores.T @ pooled + L2 * W2
            d_b2 = d_scores.sum(axis=0)
            d_pooled = d_scores @ W2

            d_relu = np.zeros_like(relu_out)
            for i in range(B):
                for f in range(F):
                    idx_max = argmax_idx[i, f]
                    if relu_out[i, idx_max, f] > 0:
                        d_relu[i, idx_max, f] = d_pooled[i, f]

            d_W1 = np.zeros_like(W1)
            d_b1 = np.zeros_like(b1)
            for f in range(F):
                for k in range(K):
                    d_W1[f, k] = np.sum(d_relu[:, :, f] * padded[:, k:k+d]) + L2 * W1[f, k]
                d_b1[f] = np.sum(d_relu[:, :, f])

            grads = [d_W1, d_b1, d_W2, d_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = mean.tobytes() + std.tobytes() + W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)(d*2 + F*K + F + C*F + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W1 = ptr; ptr += F * K;
    float *b1 = ptr; ptr += F;
    float *W2 = ptr; ptr += C * F;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(d * sizeof(float));
    float *padded = malloc((d + 2) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }

        padded[0] = 0.0f;
        memcpy(padded + 1, input, d * sizeof(float));
        padded[d + 1] = 0.0f;

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[j + kk] * W1[f * K + kk];
                }
                float val = sum > 0 ? sum : 0;
                conv_out[j * F + f] = val;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W2[c * F + f];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```