```hypothesis
Family: label-cnn1d. A 1D convolutional network (16 filters, kernel 5, valid conv, ReLU, global average pooling, linear) captures local temporal patterns (spikes, frequency shifts) better than a linear model on raw bytes. If dev accuracy does not exceed label-linear, it suggests anomalies are not local or the linear model on quantized sinusoids is already optimal.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters
K = 16          # number of filters
L = 5           # kernel size
EPOCHS = 50
BATCH = 64
LR = 1e-3
L2 = 1e-4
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # normalize globally
    X = X_bytes.astype(np.float32)
    mean = X.mean()
    std = X.std() or 1.0
    X = (X - mean) / std

    # initialize weights
    # conv: (K, L)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # linear: (K, C)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - L + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)

            # forward
            # conv: (B, out_len, K)
            conv_out = np.zeros((len(idx), out_len, K), np.float32)
            for k in range(K):
                for p in range(out_len):
                    conv_out[:, p, k] = np.dot(x[:, p:p+L], W_conv[k]) + b_conv[k]
            h = np.maximum(conv_out, 0)  # ReLU
            # global average pooling
            pool = h.mean(axis=1)        # (B, K)
            logits = pool @ W_lin + b_lin  # (B, C)

            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)   # (B, C)

            # backward linear
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T   # (B, K)

            # backward ReLU
            grad_h = grad_pool[:, None, :] * (h > 0)   # (B, out_len, K)

            # backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                grad_b_conv[k] = grad_h[:, :, k].sum()
                for p in range(out_len):
                    grad_W_conv[k] += (grad_h[:, p, k][:, None] * x[:, p:p+L]).sum(axis=0)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export weights
    # magic, d, K, L, C, out_len
    header = struct.pack("<5i", 0x434E4E31, d, K, L, C)
    # mean, std
    header += struct.pack("<2f", mean, std)
    # conv weights (K, L) row-major
    body = W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || L <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - L + 1;
    size_t expected = 20 + 2*4 + (size_t)K*L*4 + K*4 + (size_t)K*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *W_conv = ptr; ptr += K * L;
    const float *b_conv = ptr; ptr += K;
    const float *W_lin = ptr; ptr += K * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(K * out_len * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - mean) / std;

        // convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + f * L;
            float bf = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bf;
                for (int l = 0; l < L; l++) sum += xf[p + l] * wf[l];
                conv_out[f * out_len + p] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[f * out_len + p];
            pool[f] = sum / out_len;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pool[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```