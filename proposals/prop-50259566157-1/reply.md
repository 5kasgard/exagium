```hypothesis
Family: label-tscnn (1D CNN for time-series anomaly detection).
Why: The anomalies (spike, level shift, frequency change) are local or global temporal patterns that a linear per-position model cannot capture well. A small 1D convolution with ReLU and global max-pooling learns translation-invariant feature detectors (e.g., edge/step detectors, frequency-change detectors) and is still extremely cheap at inference (≈8 filters × 5 taps × 64 steps). The model has ~80 weights, so it fits in cache and is deterministic.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% or if inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-tscnn: 1D CNN for 64-sample quantized time-series anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (1,64) -> Conv1d(8 filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Exported weights.bin format (little-endian):
  int32 magic=0x54534331, d=64, C=2, conv_out=8, kernel=5
  float32 conv_weight[8][5], conv_bias[8], fc_weight[2][8], fc_bias[2]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
CONV_OUT, KERNEL = 8, 5
PAD = KERNEL // 2  # 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(batch_u8):
    """batch_u8: (N,64) uint8 -> (N,1,64) float32 in [-4,4]"""
    return (batch_u8.astype(np.float32) / 255.0 * 8.0 - 4.0)[:, None, :]


def softmax_cross_entropy_grad(logits, y):
    """logits (N,C), y (N,) -> gradient (N,C)"""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_u8 = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_u8.shape[0]
    X = dequantize(X_u8)  # (N,1,64)

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = 1 * KERNEL
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_OUT, 1, KERNEL)).astype(np.float32))
    conv_b = np.zeros(CONV_OUT, np.float32)
    # Xavier for fc
    fc_w = (rng.uniform(-1, 1, (2, CONV_OUT)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (N,1,64)
        N = x.shape[0]
        # conv
        out_len = 64
        conv_out = np.zeros((N, CONV_OUT, out_len), np.float32)
        for f in range(CONV_OUT):
            w = conv_w[f, 0]  # (5,)
            b = conv_b[f]
            for i in range(out_len):
                s = b
                for k in range(KERNEL):
                    idx = i - PAD + k
                    if 0 <= idx < 64:
                        s += x[:, 0, idx] * w[k]
                conv_out[:, f, i] = s
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool
        pooled = conv_out.max(axis=2)  # (N, CONV_OUT)
        # fc
        logits = pooled @ fc_w.T + fc_b  # (N,2)
        return logits, conv_out, pooled

    def backward(grad_logits, conv_out, pooled, x):
        # grad_logits: (N,2)
        N = grad_logits.shape[0]
        # fc grads
        grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)
        # pooled grad
        grad_pooled = grad_logits @ fc_w  # (N, CONV_OUT)
        # max-pool grad: route to max positions
        grad_conv_out = np.zeros_like(conv_out)
        for n in range(N):
            for f in range(CONV_OUT):
                max_idx = np.argmax(conv_out[n, f])
                grad_conv_out[n, f, max_idx] = grad_pooled[n, f]
        # ReLU grad
        grad_conv_out[conv_out <= 0] = 0
        # conv grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(CONV_OUT):
            grad_conv_b[f] = grad_conv_out[:, f].sum()
            for k in range(KERNEL):
                s = 0.0
                for i in range(64):
                    idx = i - PAD + k
                    if 0 <= idx < 64:
                        s += (grad_conv_out[:, f, i] * x[:, 0, idx]).sum()
                grad_conv_w[f, 0, k] = s + L2 * conv_w[f, 0, k]
        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, conv_out, pooled = forward(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(grad_logits, conv_out, pooled, xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54534331
    header = struct.pack("<5i", magic, 64, 2, CONV_OUT, KERNEL)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tscnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized time series). Output record: 1 byte class (0/1).
 * Weights format: int32 magic=0x54534331, d=64, C=2, conv_out=8, kernel=5;
 * float32 conv_w[8][5], conv_b[8], fc_w[2][8], fc_b[2]. */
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
    if (nw < 20 || hd[0] != 0x54534331) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], conv_out = hd[3], kernel = hd[4];
    if (d != 64 || C != 2 || conv_out != 8 || kernel != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (conv_out * kernel + conv_out + C * conv_out + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += conv_out * kernel;
    const float *conv_b = p; p += conv_out;
    const float *fc_w = p; p += C * conv_out;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], conv_out_arr[8][64], pooled[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* dequantize: byte -> [-4,4] */
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        /* conv + ReLU */
        for (int f = 0; f < 8; f++) {
            const float *w = conv_w + f * 5;
            float b = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float s = b;
                for (int kk = 0; kk < 5; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < 64) s += xf[idx] * w[kk];
                }
                conv_out_arr[f][t] = s > 0.0f ? s : 0.0f;
            }
        }
        /* global max pool */
        for (int f = 0; f < 8; f++) {
            float m = conv_out_arr[f][0];
            for (int t = 1; t < 64; t++) if (conv_out_arr[f][t] > m) m = conv_out_arr[f][t];
            pooled[f] = m;
        }
        /* fc */
        for (int c = 0; c < 2; c++) {
            float s = fc_b[c];
            const float *w = fc_w + c * 8;
            for (int f = 0; f < 8; f++) s += pooled[f] * w[f];
            logits[c] = s;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```