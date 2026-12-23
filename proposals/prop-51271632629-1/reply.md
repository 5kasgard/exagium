```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolutions detect well. A tiny conv layer (8 filters of length 5) with ReLU and max pooling captures these non-linearities with few parameters, improving over linear models while keeping inference fast (O(d*K*L) operations).  
Failure: Dev accuracy not above label-linear baseline, or inference cost per item exceeds ~2x label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
K = 8          # number of filters
L = 5          # filter length
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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

    # Per-position normalization (using all training data)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std   # shape (n, d)

    # Initialize weights
    # conv: (K, L)
    scale = math.sqrt(2.0 / L)  # He init for ReLU
    W_conv = rng.normal(0, scale, (K, L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # linear: (K, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv
        out_len = d - L + 1
        conv_out = np.zeros((B, K, out_len), np.float32)
        for k in range(K):
            for i in range(out_len):
                conv_out[:, k, i] = x[:, i:i+L] @ W_conv[k] + b_conv[k]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling
        pooled = conv_out.max(axis=2)   # (B, K)
        # linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, conv_out

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            logits, pooled, conv_out = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backprop
            # linear
            dW_lin = pooled.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpooled = dlogits @ W_lin.T   # (B, K)

            # max pooling: gradient only to max positions
            dconv_out = np.zeros_like(conv_out)
            for k in range(K):
                max_idx = conv_out[:, k, :].argmax(axis=1)
                for b in range(len(idx)):
                    dconv_out[b, k, max_idx[b]] = dpooled[b, k]

            # ReLU
            dconv_out[conv_out <= 0] = 0

            # conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for k in range(K):
                for i in range(out_len):
                    dW_conv[k] += (xb[:, i:i+L].T @ dconv_out[:, k, i]).astype(np.float32)
                    db_conv[k] += dconv_out[:, k, i].sum()
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434F4E56 ("CONV")
    # Header: magic, d, K, L, C (5 int32)
    header = struct.pack("<5i", 0x434F4E56, d, K, L, C)
    # Arrays in order: mean[d], std[d], W_conv[K*L], b_conv[K], W_lin[K*C], b_lin[C]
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int out_len = d - L + 1;
    long expected = 20 + (long)(d + d + K*L + K + K*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)K * out_len * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv + ReLU
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + (long)f * L;
            float bf = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bf;
                for (int l = 0; l < L; l++) sum += x_norm[t + l] * wf[l];
                conv_out[(long)f * out_len + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < K; f++) {
            float mx = conv_out[(long)f * out_len];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[(long)f * out_len + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```