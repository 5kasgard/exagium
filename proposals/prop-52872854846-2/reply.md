```hypothesis
Family "anomcnn": a tiny 1D CNN (per-position z-scoring → 16 filters of kernel 3, padding 1 → ReLU → global max-pool → linear) for the anomaly task. The anomalies (spikes, level shifts, frequency changes) are local or spectral; a small CNN should detect them better than a linear model while staying extremely fast (≈3k instructions/item). If dev accuracy does not exceed label-linear (0.9695), the anomalies are not sufficiently local or the model capacity is too low.
```

```python
"""anomcnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x414E4F4D, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 16          # number of filters
K = 3           # kernel size
PAD = 1         # padding to keep length 64
C = 2           # classes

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

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # He init for conv, Xavier for linear
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute indices for im2col (valid for all batches)
    # For each output position p in 0..63, the kernel covers p-1, p, p+1 with padding.
    # We'll implement conv as explicit loops for clarity and because n is small.

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, d) -> (B, F, d)
            conv_out = np.zeros((B, F, d), np.float32)
            for f in range(F):
                w = W_conv[f]
                for p in range(d):
                    # input indices with padding
                    val = b_conv[f]
                    for k in range(K):
                        ip = p - PAD + k
                        if 0 <= ip < d:
                            val += x[:, ip] * w[k]
                    conv_out[:, f, p] = val
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time
            pool_out = relu_out.max(axis=2)           # (B, F)
            # Linear
            logits = pool_out @ W_lin + b_lin         # (B, C)

            # Softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Backward linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T              # (B, F)

            # Backward max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    max_pos = np.argmax(relu_out[b, f])
                    grad_relu[b, f, max_pos] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                grad_b_conv[f] = grad_conv[:, f].sum()
                for k in range(K):
                    w_grad = 0.0
                    for p in range(d):
                        ip = p - PAD + k
                        if 0 <= ip < d:
                            w_grad += (x[:, ip] * grad_conv[:, f, p]).sum()
                    grad_W_conv[f, k] = w_grad + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x414E4F4D, d, F, K, C)
    # mean[d], std[d] as float32
    body = mean.astype(np.float32).tobytes() + std.astype(np.float32).tobytes()
    # W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]
    body += W_conv.astype(np.float32).tobytes() + b_conv.astype(np.float32).tobytes()
    body += W_lin.astype(np.float32).tobytes() + b_lin.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 20 + (size_t)(d*2 + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin  = ptr; ptr += F * C;
    const float *b_lin  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * d);
    float *relu_max = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU + max pool per filter
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float val = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int ip = p - 1 + kk;
                    if (ip >= 0 && ip < d) val += xn[ip] * W_conv[f * K + kk];
                }
                conv_out[f * d + p] = val;
                if (val > maxv) maxv = val;
            }
            relu_max[f] = maxv > 0 ? maxv : 0;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += relu_max[f] * W_lin[f * C + c];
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