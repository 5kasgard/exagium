```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a 1D convolutional network can capture better than per-byte linear models. A tiny CNN with 8 filters of kernel size 5, global average pooling, and a dense layer should achieve higher accuracy than label-linear with minimal inference cost (~5000 ops/item). If dev accuracy does not exceed label-linear by at least 0.5%, the family is not justified.
```

```python
"""label-cnn1d: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> conv1d(8 filters, kernel=5, padding=2) -> ReLU -> global avg pool -> dense(2).
Exported weights: magic 0x434E4E31, d, C, conv_out, k; then float32 arrays in order:
conv_weight[conv_out][k], conv_bias[conv_out], dense_weight[conv_out][C], dense_bias[C]."""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
CONV_OUT, KERNEL = 8, 5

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
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Normalize to [-1, 1]
    X = (X.astype(np.float32) - 127.5) / 127.5

    # He initialization for ReLU
    conv_w = (rng.uniform(-1, 1, (CONV_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(CONV_OUT, np.float32)
    dense_w = (rng.uniform(-1, 1, (CONV_OUT, C)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            # Pad for convolution: padding=2 on both sides
            xb_pad = np.pad(xb, ((0,0),(2,2)), mode='constant')  # (B, 68)
            windows = sliding_window_view(xb_pad, KERNEL, axis=1)  # (B, 64, 5)
            conv_out = np.einsum('bij,fj->bif', windows, conv_w) + conv_b  # (B, 64, CONV_OUT)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)  # (B, CONV_OUT)
            logits = pool @ dense_w + dense_b  # (B, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradients
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1
            dlogits /= B

            # Dense gradients
            g_dense_w = pool.T @ dlogits
            g_dense_b = dlogits.sum(axis=0)
            dpool = dlogits @ dense_w.T  # (B, CONV_OUT)

            # Pooling gradient (global average)
            drelu = dpool[:, None, :] / 64.0  # (B, 1, CONV_OUT) -> broadcast to (B, 64, CONV_OUT)
            # ReLU gradient
            drelu[conv_out <= 0] = 0

            # Conv gradients
            g_conv_w = np.einsum('bij,bif->fj', windows, drelu)
            g_conv_b = drelu.sum(axis=(0,1))

            # L2 regularization
            g_conv_w += L2 * conv_w
            g_dense_w += L2 * dense_w

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, CONV_OUT, KERNEL)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N */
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
    int d = hd[1], C = hd[2], conv_out = hd[3], kernel = hd[4];
    if (d != 64 || C != 2 || conv_out != 8 || kernel != 5) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected_floats = (long)conv_out * kernel + conv_out + (long)conv_out * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += conv_out * kernel;
    const float *conv_b = p; p += conv_out;
    const float *dense_w = p; p += conv_out * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU + accumulate for global average pooling
        for (int f = 0; f < conv_out; f++) pool[f] = 0.0f;

        for (int t = 0; t < d; t++) {
            for (int f = 0; f < conv_out; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t - 2 + kk; // padding=2
                    float val = (idx >= 0 && idx < d) ? in[idx] : 0.0f;
                    sum += val * conv_w[f * kernel + kk];
                }
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        for (int f = 0; f < conv_out; f++) pool[f] /= d;

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < conv_out; f++) sum += pool[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```