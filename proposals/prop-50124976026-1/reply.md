```hypothesis
Family: label-cnn1d (small 1D CNN with 8 filters of size 3, global max pooling, linear head).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture jointly. A tiny CNN learns shift-invariant detectors for these patterns, with far fewer parameters (50 vs 32k) and lower inference cost (~1.5k FLOPs/item).  
Failure: If dev accuracy does not beat label-linear by at least 0.5 percentage points, the hypothesis is wrong.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
NUM_FILTERS = 8
FILTER_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 200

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
    d = card["input"]["bytes"]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Normalize input to [-1, 1]
    X_norm = (X.astype(np.float32) - 128.0) / 128.0  # shape (n, 64)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / FILTER_SIZE), size=(NUM_FILTERS, FILTER_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X_norm.shape[0]
    indices = np.arange(n)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            b = x_batch.shape[0]

            # Forward: convolution with padding=1
            conv_out = np.zeros((b, NUM_FILTERS, d), dtype=np.float32)
            for f in range(NUM_FILTERS):
                w = conv_w[f]
                for i_pos in range(d):
                    total = conv_b[f]
                    for k in range(FILTER_SIZE):
                        pos = i_pos - 1 + k
                        if 0 <= pos < d:
                            total += w[k] * x_batch[:, pos]
                    conv_out[:, f, i_pos] = total
            np.maximum(conv_out, 0, out=conv_out)  # ReLU

            # Global max pooling
            pooled = conv_out.max(axis=2)  # (b, F)

            # Linear
            logits = pooled @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(b), y_batch] -= 1.0
            grad_logits /= b

            # Backprop linear
            grad_lin_w = pooled.T @ grad_logits
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T

            # Backprop ReLU
            grad_conv_out = grad_pooled[:, :, np.newaxis] * (conv_out > 0)

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for i_pos in range(d):
                    g = grad_conv_out[:, f, i_pos]
                    grad_conv_b[f] += g.sum()
                    for k in range(FILTER_SIZE):
                        pos = i_pos - 1 + k
                        if 0 <= pos < d:
                            grad_conv_w[f, k] += (g * x_batch[:, pos]).sum()

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, F, K, C, then conv_w, conv_b, lin_w, lin_b (all float32 little-endian)
    out = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, FILTER_SIZE, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)(F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *ptr = (float *)(wb + 20);
    float *conv_w = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *lin_w = ptr; ptr += F * C;
    float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64];
    float conv_out[8][64];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - 128.0f) / 128.0f;
        }
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - 1 + kk;
                    if (idx >= 0 && idx < d) {
                        sum += conv_w[f * K + kk] * input[idx];
                    }
                }
                conv_out[f][j] = sum > 0.0f ? sum : 0.0f;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f][0];
            for (int j = 1; j < d; j++) {
                if (conv_out[f][j] > maxv) maxv = conv_out[f][j];
            }
            pooled[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```