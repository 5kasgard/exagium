```hypothesis
Family: label-conv1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample sinusoids. Convolutional filters scan the sequence, ReLU + max pooling captures the strongest local response regardless of position, and a tiny linear head classifies. This exploits translation invariance and should beat a linear model on raw bytes.  
Failure: If dev accuracy does not exceed label-linear by ≥1 pp, the added complexity is not justified.
```

```python
"""label-conv1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: input 64 bytes -> global normalization -> conv1d (8 filters, kernel 3, no padding)
-> ReLU -> global max pooling (8) -> linear (2) -> softmax.
Training: Adam lr=1e-3, L2=1e-4, batch 64, epochs 50.
Weights format: magic 0x434F4E56, d, F, K, C, mean, std, W_conv[F,K], b_conv[F], W_fc[F,C], b_fc[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3
NUM_CLASSES = 2
MAGIC = 0x434F4E56  # 'CONV'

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
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Global normalization
    mean = X_bytes.mean().astype(np.float32)
    std = X_bytes.std().astype(np.float32)
    if std == 0:
        std = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (n, 64)

    rng = np.random.default_rng(SEED)
    F, K = NUM_FILTERS, KERNEL_SIZE
    # He initialization for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    # Xavier for fc
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for convolution
    conv_out_len = d - K + 1  # 62

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            x = X[idx]          # (b, 64)
            y_batch = y[idx]    # (b,)
            b = x.shape[0]

            # Forward
            # conv: (b, 62, F)
            conv = np.zeros((b, conv_out_len, F), np.float32)
            for f in range(F):
                w = W_conv[f]
                for p in range(conv_out_len):
                    conv[:, p, f] = np.dot(x[:, p:p+K], w) + b_conv[f]
            relu = np.maximum(conv, 0)
            # global max pooling + argmax
            pooled = np.max(relu, axis=1)           # (b, F)
            max_idx = np.argmax(relu, axis=1)       # (b, F)
            logits = pooled @ W_fc + b_fc           # (b, C)
            # softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(b), y_batch] -= 1.0
            grad_logits /= b

            # Backprop fc
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T      # (b, F)

            # Backprop max pooling
            grad_relu = np.zeros_like(relu)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, max_idx[i, f], f] = grad_pooled[i, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for p in range(conv_out_len):
                    g = grad_conv[:, p, f]          # (b,)
                    grad_b_conv[f] += g.sum()
                    for k in range(K):
                        grad_W_conv[f, k] += np.dot(g, x[:, p + k])
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += struct.pack("<2f", mean, std)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t *)wbuf;
    if (hdr[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hdr[1];
    int F = (int)hdr[2];
    int K = (int)hdr[3];
    int C = (int)hdr[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }

    float *fp = (float *)(hdr + 5);
    float mean = fp[0];
    float std = fp[1];
    float *W_conv = fp + 2;
    float *b_conv = W_conv + F * K;
    float *W_fc = b_conv + F;
    float *b_fc = W_fc + F * C;
    long expected = 20 + 8 + 4L * (2 + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int conv_out_len = d - K + 1;  // 62
    float *conv = malloc(sizeof(float) * conv_out_len * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute conv + ReLU
        for (int f = 0; f < F; f++) {
            pooled[f] = -INFINITY;
            for (int p = 0; p < conv_out_len; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    float val = (xi[p + kk] - mean) / std;
                    sum += val * W_conv[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > pooled[f]) pooled[f] = relu;
            }
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```