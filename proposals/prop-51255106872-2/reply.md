```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5) with global average pooling and a linear head.  
Why: anomalies are local temporal patterns (spikes, steps, frequency changes) that per-position linear models miss; learned convolutional filters capture these efficiently.  
Failure signal: if dev accuracy does not exceed label-linear, the anomalies are not local or the model capacity is too small.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on the tuning split: last 20% of train.in)
K, L, LR, L2, BATCH, EPOCHS, SEED = 8, 5, 3e-3, 1e-4, 64, 100, 1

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
    out_len = d - L + 1

    # Per-position z-scoring on all training data
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X.astype(np.float32) - mean) / std)

    rng = np.random.default_rng(SEED)
    # He init for conv, Xavier for linear
    W_conv = rng.normal(0, np.sqrt(2.0 / L), size=(K, L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = rng.normal(0, np.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = Z.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)

            # Forward: im2col via sliding_window_view
            patches = np.lib.stride_tricks.sliding_window_view(x, L, axis=1)  # (B, out_len, L)
            conv_out = np.einsum('bli,ki->blk', patches, W_conv) + b_conv    # (B, out_len, K)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                                 # (B, K)
            logits = pool_out @ W_lin + b_lin                                # (B, C)

            # Cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)

            # Backward linear
            grad_W_lin = pool_out.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T                                # (B, K)

            # Backward pooling (average)
            grad_relu = grad_pool[:, None, :] / out_len                      # (B, out_len, K)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_W_conv = np.einsum('blk,bli->ki', grad_conv, patches)
            grad_b_conv = grad_conv.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, L, C, mean[d], std[d], W_conv[K*L], b_conv[K], W_lin[K*C], b_lin[C]
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, L, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    int out_len = d - L + 1;
    long expected = 20L + 8L*d + 4L*K*(L + 1 + C) + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin  = b_conv + K;
    const float *b_lin  = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(sizeof(float) * d);
    float *pool  = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) inorm[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU + global average pooling
        for (int f = 0; f < K; f++) pool[f] = 0.0f;
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < K; f++) {
                float acc = b_conv[f];
                const float *wf = W_conv + (long)f * L;
                for (int l = 0; l < L; l++) acc += inorm[p + l] * wf[l];
                if (acc > 0.0f) pool[f] += acc;
            }
        }
        for (int f = 0; f < K; f++) pool[f] /= out_len;

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < K; f++) acc += pool[f] * W_lin[(long)f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```