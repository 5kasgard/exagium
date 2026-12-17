```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that are translation-invariant. A small 1D CNN with 4 filters of kernel size 5 can detect local anomalies (spikes) and changes (level shifts) while being efficient. The CNN with global max pooling aggregates the most anomalous response across time. This should outperform a linear model on per-position features because it captures local interactions. If the CNN does not beat label-linear on dev accuracy, it may be because the anomalies are not local or the model capacity is too low.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64 bytes -> dequantize to float -> conv1d(1,4,k=5) + ReLU -> global max pool -> linear(4,2).
Exported weights: magic 0x434E4E31, kernel_size, in_ch, out_ch, num_classes;
float32 conv_w[out_ch][in_ch][kernel_size], conv_b[out_ch], fc_w[out_ch][num_classes], fc_b[num_classes]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
KERNEL = 5
OUT_CH = 4
IN_CH = 1
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(x_bytes):
    # x_bytes: (N, 64) uint8
    return (x_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # range [-4, 4]


def conv1d_forward(x, w, b):
    # x: (N, L, IN_CH), w: (OUT_CH, IN_CH, K), b: (OUT_CH,)
    N, L, _ = x.shape
    K = w.shape[2]
    L_out = L - K + 1
    out = np.zeros((N, L_out, OUT_CH), dtype=np.float32)
    for n in range(N):
        for oc in range(OUT_CH):
            acc = b[oc]
            for ic in range(IN_CH):
                for k in range(K):
                    acc += x[n, :, ic] * w[oc, ic, k]  # broadcasting over time
            out[n, :, oc] = acc
    return out


def relu(x):
    return np.maximum(x, 0)


def global_max_pool(x):
    # x: (N, L, C) -> (N, C)
    return np.max(x, axis=1)


def linear_forward(x, w, b):
    # x: (N, C), w: (C, NUM_CLASSES), b: (NUM_CLASSES,)
    return x @ w + b


def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X_bytes.shape[1] == 64
    N = X_bytes.shape[0]

    # Split for validation (last 20%) to possibly tune epochs, but we train on all for final.
    # We'll just train on all data with fixed epochs.
    rng = np.random.default_rng(SEED)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    conv_b = np.zeros(OUT_CH, dtype=np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / OUT_CH), (OUT_CH, NUM_CLASSES)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_names = ["conv_w", "conv_b", "fc_w", "fc_b"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    X_float = dequantize(X_bytes)  # (N, 64)
    X_float = X_float[:, :, None]  # (N, 64, 1)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_float[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv1d_forward(x_batch, conv_w, conv_b)
            relu_out = relu(conv_out)
            pool_out = global_max_pool(relu_out)
            logits = linear_forward(pool_out, fc_w, fc_b)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, 2)

            # Backward linear
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = np.sum(grad_logits, axis=0)
            grad_pool = grad_logits @ fc_w.T  # (B, OUT_CH)

            # Backward global max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for n in range(len(idx)):
                for oc in range(OUT_CH):
                    max_pos = np.argmax(relu_out[n, :, oc])
                    grad_relu[n, max_pos, oc] = grad_pool[n, oc]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv1d
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for n in range(len(idx)):
                for oc in range(OUT_CH):
                    grad_conv_b[oc] += np.sum(grad_conv[n, :, oc])
                    for ic in range(IN_CH):
                        for k in range(KERNEL):
                            grad_conv_w[oc, ic, k] += np.sum(grad_conv[n, :, oc] * x_batch[n, k:k+conv_out.shape[1], ic])
            grad_conv_w += L2 * conv_w

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, KERNEL, IN_CH, OUT_CH, NUM_CLASSES)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int kernel = hd[1], in_ch = hd[2], out_ch = hd[3], num_classes = hd[4];
    if (in_ch != 1 || num_classes != 2) { fprintf(stderr, "unsupported shape\n"); return 3; }
    long expected = 20
        + (long)out_ch * in_ch * kernel
        + out_ch
        + (long)out_ch * num_classes
        + num_classes;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += (long)out_ch * in_ch * kernel;
    const float *conv_b = p; p += out_ch;
    const float *fc_w = p; p += (long)out_ch * num_classes;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((64 - kernel + 1) * out_ch * sizeof(float));
    float *pool_out = malloc(out_ch * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and conv1d
        int L_out = 64 - kernel + 1;
        for (int oc = 0; oc < out_ch; oc++) {
            for (int t = 0; t < L_out; t++) {
                float acc = conv_b[oc];
                for (int ic = 0; ic < in_ch; ic++) {
                    for (int kk = 0; kk < kernel; kk++) {
                        float val = (xi[t + kk] / 255.0f) * 8.0f - 4.0f;
                        acc += val * conv_w[(oc * in_ch + ic) * kernel + kk];
                    }
                }
                conv_out[t * out_ch + oc] = acc > 0 ? acc : 0; // ReLU fused
            }
        }

        // Global max pool
        for (int oc = 0; oc < out_ch; oc++) {
            float maxv = -1e30f;
            for (int t = 0; t < L_out; t++) {
                float v = conv_out[t * out_ch + oc];
                if (v > maxv) maxv = v;
            }
            pool_out[oc] = maxv;
        }

        // Linear
        for (int c = 0; c < num_classes; c++) {
            float acc = fc_b[c];
            for (int oc = 0; oc < out_ch; oc++) {
                acc += pool_out[oc] * fc_w[oc * num_classes + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```