```hypothesis
Family: label-cnn1d (1D convolutional net with max-pooling).  
Why: Anomalies are local (spike, level shift) or global (frequency change). A small 1D CNN (kernel=5, 8 filters) learns shift-invariant detectors for such patterns, then max-pools over time. This captures temporal structure ignored by per-position linear models, yet stays tiny (~200 params) for fast inference.  
Failure sign: Dev accuracy ≤ label-linear (≈90%) or CPU cost per item not lower.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 5          # kernel size
F = 8          # number of filters
C = 2          # classes
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalize per position on all training data
    means = X.mean(axis=0).astype(np.float32)
    stds = X.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X_norm = (X - means) / stds  # (n, d)

    # Initialize parameters
    conv_W = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    L = d - K + 1  # conv output length

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]
            b = x.shape[0]

            # Forward
            conv_out = np.zeros((b, F, L), dtype=np.float32)
            for f in range(F):
                for t_pos in range(L):
                    conv_out[:, f, t_pos] = (x[:, t_pos:t_pos+K] @ conv_W[f]) + conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=2)
            logits = pool_out @ fc_W + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # Backprop
            grad_fc_W = pool_out.T @ grad_logits
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_W.T

            argmax = relu_out.argmax(axis=2)
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, f, argmax[i, f]] = grad_pool[i, f]

            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for t_pos in range(L):
                    grad_conv_W[f] += (grad_conv[:, f, t_pos][:, None] * x[:, t_pos:t_pos+K]).sum(axis=0)
                    grad_conv_b[f] += grad_conv[:, f, t_pos].sum()

            grad_conv_W += L2 * conv_W
            grad_fc_W += L2 * fc_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, K, F, C (int32); then means, stds, conv_W, conv_b, fc_W, fc_b (float32)
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, F, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int L = d - K + 1;
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *means = ptr; ptr += d;
    float *stds = ptr; ptr += d;
    float *conv_W = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *fc_W = ptr; ptr += F * C;
    float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float norm[64];
    float conv_out[8][60];
    float pool_out[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - means[j]) / stds[j];
        }
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * conv_W[f * K + kk];
                }
                conv_out[f][t] = sum > 0 ? sum : 0;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f][0];
            for (int t = 1; t < L; t++) {
                if (conv_out[f][t] > maxv) maxv = conv_out[f][t];
            }
            pool_out[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * fc_W[f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```