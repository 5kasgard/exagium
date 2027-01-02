```hypothesis
Family: tinycnn — a 1-layer 1D CNN (8 filters, kernel 5, stride 2) with ReLU, global max+avg pooling (16 features), and a 2-class linear head. Anomalies (spikes, level shifts, frequency changes) produce distinct local patterns in the 64-sample quantized sinusoids; a tiny CNN learns matched filters for these with strong weight sharing. Only ~82 learned parameters (40 filter weights + 8 biases + 32 head weights + 2 biases) so it trains fast, generalizes well on 4k samples, and infers in ~3k ops. Failure if dev accuracy < 0.978 or instructions/item > 5000.
```

```python
import json, math, struct, sys

import numpy as np

# TinyCNN hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
N_FILTERS = 8
KERNEL = 5
STRIDE = 2
N_CLASSES = 2
# Input length fixed by card
IN_LEN = 64
OUT_LEN = (IN_LEN - KERNEL) // STRIDE + 1  # 30
N_FEATURES = N_FILTERS * 2  # max + avg per filter


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(x_uint8):
    """Inverse of (x+4)/8*255 clipped to 0..255"""
    return (x_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    assert card["classes"] == N_CLASSES

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Dequantize once
    X = dequantize(X_bytes)  # (N, 64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights: He init for ReLU
    # Filters: (N_FILTERS, KERNEL)
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (N_FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Head: (N_FEATURES, N_CLASSES)
    W_head = (rng.normal(0, math.sqrt(2.0 / N_FEATURES), (N_FEATURES, N_CLASSES))).astype(np.float32)
    b_head = np.zeros(N_CLASSES, np.float32)

    params = [W_conv, b_conv, W_head, b_head]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute output positions for vectorized conv
    # For each filter, we compute dot product at positions 0,2,4,...,58 (30 positions)
    # We can do this with im2col or just loop over positions (N=4000 small)
    # Use im2col for speed: (N, OUT_LEN, KERNEL) -> (N*OUT_LEN, KERNEL)
    # But we have N_FILTERS filters, so we need (N_FILTERS, KERNEL) @ (KERNEL, N*OUT_LEN)
    # Simpler: for each position, gather KERNEL elements and do matmul.
    # Let's just loop over positions; 30 * 4000 = 120k iterations, fine.

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]  # (B, 64)
            yy = y[idx]
            B = x.shape[0]

            # Forward conv: (B, OUT_LEN, N_FILTERS)
            conv_out = np.zeros((B, OUT_LEN, N_FILTERS), np.float32)
            for p in range(OUT_LEN):
                start = p * STRIDE
                patch = x[:, start:start + KERNEL]  # (B, KERNEL)
                conv_out[:, p, :] = patch @ W_conv.T + b_conv  # (B, N_FILTERS)
            h = np.maximum(conv_out, 0)  # ReLU

            # Global max and avg pooling per filter
            h_max = h.max(axis=1)  # (B, N_FILTERS)
            h_avg = h.mean(axis=1)  # (B, N_FILTERS)
            feat = np.concatenate([h_max, h_avg], axis=1)  # (B, N_FEATURES)

            # Head
            logits = feat @ W_head + b_head  # (B, 2)
            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Gradients
            grad_W_head = feat.T @ grad_logits + L2 * W_head
            grad_b_head = grad_logits.sum(axis=0)

            grad_feat = grad_logits @ W_head.T  # (B, N_FEATURES)
            grad_h_max = grad_feat[:, :N_FILTERS]
            grad_h_avg = grad_feat[:, N_FILTERS:]

            # Backprop through pooling
            # max: gradient goes to argmax position
            # avg: gradient distributed equally
            grad_h = np.zeros_like(h)  # (B, OUT_LEN, N_FILTERS)
            # max
            max_pos = h.argmax(axis=1)  # (B, N_FILTERS)
            for b in range(B):
                for f in range(N_FILTERS):
                    grad_h[b, max_pos[b, f], f] += grad_h_max[b, f]
            # avg
            grad_h += grad_h_avg[:, None, :] / OUT_LEN

            # ReLU mask
            grad_h[h == 0] = 0

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for p in range(OUT_LEN):
                start = p * STRIDE
                patch = x[:, start:start + KERNEL]  # (B, KERNEL)
                grad_W_conv += patch.T @ grad_h[:, p, :]  # (KERNEL, N_FILTERS)
                grad_b_conv += grad_h[:, p, :].sum(axis=0)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_head, grad_b_head]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 'TCN1' = 0x314E4354
    # int32: magic, IN_LEN, N_FILTERS, KERNEL, STRIDE, N_FEATURES, N_CLASSES
    # float32: W_conv [N_FILTERS, KERNEL], b_conv [N_FILTERS], W_head [N_FEATURES, N_CLASSES], b_head [N_CLASSES]
    magic = 0x314E4354
    header = struct.pack("<7i", magic, IN_LEN, N_FILTERS, KERNEL, STRIDE, N_FEATURES, N_CLASSES)
    body = (
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_head.astype("<f4").tobytes() +
        b_head.astype("<f4").tobytes()
    )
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
    if (nw < 28 || hd[0] != 0x314E4354) { fprintf(stderr, "bad weights\n"); return 3; }
    int IN_LEN = hd[1], N_FILTERS = hd[2], KERNEL = hd[3], STRIDE = hd[4], N_FEATURES = hd[5], N_CLASSES = hd[6];
    int OUT_LEN = (IN_LEN - KERNEL) / STRIDE + 1;
    if (IN_LEN != 64 || N_FILTERS != 8 || KERNEL != 5 || STRIDE != 2 || N_FEATURES != 16 || N_CLASSES != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 28 + 4L * ((long)N_FILTERS * KERNEL + N_FILTERS + (long)N_FEATURES * N_CLASSES + N_CLASSES);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 7);
    const float *b_conv = W_conv + (long)N_FILTERS * KERNEL;
    const float *W_head = b_conv + N_FILTERS;
    const float *b_head = W_head + (long)N_FEATURES * N_CLASSES;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(sizeof(float) * OUT_LEN * N_FILTERS);
    float *h_max = malloc(sizeof(float) * N_FILTERS);
    float *h_avg = malloc(sizeof(float) * N_FILTERS);
    float *feat = malloc(sizeof(float) * N_FEATURES);
    float *logits = malloc(sizeof(float) * N_CLASSES);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != IN_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, IN_LEN); return 3; }

        // Dequantize input to float[64]
        float xf[64];
        for (int j = 0; j < IN_LEN; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Conv + ReLU
        for (int f = 0; f < N_FILTERS; f++) {
            h_max[f] = -INFINITY;
            h_avg[f] = 0.0f;
            for (int p = 0; p < OUT_LEN; p++) {
                int start = p * STRIDE;
                float sum = b_conv[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    sum += xf[start + kk] * W_conv[(long)f * KERNEL + kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[(long)p * N_FILTERS + f] = val;
                if (val > h_max[f]) h_max[f] = val;
                h_avg[f] += val;
            }
            h_avg[f] /= OUT_LEN;
        }

        // Features: max then avg
        for (int f = 0; f < N_FILTERS; f++) {
            feat[f] = h_max[f];
            feat[N_FILTERS + f] = h_avg[f];
        }

        // Linear head
        for (int c = 0; c < N_CLASSES; c++) {
            float sum = b_head[c];
            for (int f = 0; f < N_FEATURES; f++) {
                sum += feat[f] * W_head[(long)f * N_CLASSES + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < N_CLASSES; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```