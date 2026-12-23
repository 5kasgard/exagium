```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). 
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D CNN with kernel size 3 can detect them better than per-byte linear models. 8 filters keep inference cheap (~1.5k FLOPs/item). 
Failure signal: dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3) + global max pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
N_FILTERS = 8
KERNEL = 3
N_CLASSES = 2
IN_LEN = 64
OUT_LEN = IN_LEN - KERNEL + 1  # 62

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1] (quantization centers at 127.5)
    Xf = (X.astype(np.float32) - 127.5f) / 127.5f  # (n, 64)
    Xf = Xf[:, None, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (n_filters, 1, kernel)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (N_FILTERS, 1, KERNEL)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Linear weights: (n_filters, n_classes)
    W_lin = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, N_CLASSES)).astype(np.float32)
    b_lin = np.zeros(N_CLASSES, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, 1, 64)
        B = x.shape[0]
        # Conv valid
        conv_out = np.zeros((B, N_FILTERS, OUT_LEN), np.float32)
        for f in range(N_FILTERS):
            for i in range(OUT_LEN):
                conv_out[:, f, i] = (x[:, 0, i:i+KERNEL] * W_conv[f, 0]).sum(axis=1)
        conv_out += b_conv[None, :, None]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time
        pool_out = relu_out.max(axis=2)  # (B, N_FILTERS)
        # Linear
        logits = pool_out @ W_lin + b_lin  # (B, 2)
        return logits, pool_out, relu_out, conv_out

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            B = xb.shape[0]

            logits, pool_out, relu_out, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, 2)

            # Gradients
            g_W_lin = pool_out.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)

            g_pool = g_logits @ W_lin.T  # (B, N_FILTERS)
            # Max pool backward: only max positions get gradient
            g_relu = np.zeros_like(relu_out)
            for f in range(N_FILTERS):
                max_pos = relu_out[:, f, :].argmax(axis=1)
                g_relu[np.arange(B), f, max_pos] = g_pool[:, f]
            # ReLU backward
            g_conv = g_relu * (conv_out > 0)
            # Conv backward
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = g_conv.sum(axis=(0, 2))
            for f in range(N_FILTERS):
                for i in range(OUT_LEN):
                    g_W_conv[f, 0] += (xb[:, 0, i:i+KERNEL].T @ g_conv[:, f, i]).astype(np.float32)
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, IN_LEN, N_FILTERS, KERNEL, N_CLASSES
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, IN_LEN, N_FILTERS, KERNEL, N_CLASSES)
    # Layout: W_conv [N_FILTERS, KERNEL], b_conv [N_FILTERS], W_lin [N_FILTERS, N_CLASSES], b_lin [N_CLASSES]
    # All float32 little-endian
    blob = hdr
    blob += W_conv.reshape(-1).astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.reshape(-1).astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 3, ReLU, global max pool, linear to 2 classes.
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int IN_LEN = hd[1], N_FILTERS = hd[2], KERNEL = hd[3], N_CLASSES = hd[4];
    if (IN_LEN != 64 || KERNEL != 3 || N_CLASSES != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int OUT_LEN = IN_LEN - KERNEL + 1;  // 62
    size_t expected = 20 + (size_t)N_FILTERS * KERNEL * 4 + N_FILTERS * 4 + (size_t)N_FILTERS * N_CLASSES * 4 + N_CLASSES * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += N_FILTERS * KERNEL;
    const float *b_conv = p; p += N_FILTERS;
    const float *W_lin = p; p += N_FILTERS * N_CLASSES;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(N_FILTERS * OUT_LEN * sizeof(float));
    float *pool_out = malloc(N_FILTERS * sizeof(float));
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != IN_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, IN_LEN); return 3; }

        // Normalize to [-1,1] and compute conv
        for (int f = 0; f < N_FILTERS; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < OUT_LEN; t++) {
                float sum = b_conv[f];
                for (int d = 0; d < KERNEL; d++) {
                    float xv = (xi[t + d] - 127.5f) / 127.5f;
                    sum += xv * W_conv[f * KERNEL + d];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[f * OUT_LEN + t] = relu;
                if (relu > maxv) maxv = relu;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < N_CLASSES; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < N_FILTERS; f++) sum += pool_out[f] * W_lin[f * N_CLASSES + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```