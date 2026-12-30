```hypothesis
Family: label-conv1d (tiny 1D CNN). Why: anomalies are local (spikes), global (level shift), or spectral (frequency change); a 5-tap convolution with 8 filters + global average pooling captures these with ~2.5k MACs/item. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64) -> norm -> Conv1d(8 filters, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(2)
Exported: magic 0x434F4E56, d, H, C, K; float32 conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

H, K = 8, 5          # 8 filters, kernel 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    assert C == 2

    # Normalize bytes to approx [-1, 1]: (x/255)*8 - 4  ->  (x - 127.5)/127.5
    Xf = (X.astype(np.float32) - 127.5) / 127.5   # (n, 64)
    Xf = Xf[:, :, None]                            # (n, 64, 1)

    rng = np.random.default_rng(SEED)
    # Conv weights: (H, K, 1) -> (H, K)
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # Linear weights: (H, C)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]                 # (b, 64, 1)
            yy = y[idx]

            # Forward: Conv1d with padding=2
            b, L, _ = x.shape
            pad = K // 2
            xpad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')  # (b, 64+4, 1)
            # im2col: (b, L, K)
            col = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1).squeeze(-1)  # (b, 64, K)
            # Conv: (b, 64, K) @ (H, K)^T -> (b, 64, H)
            conv_out = col @ conv_w.T + conv_b          # (b, 64, H)
            relu_out = np.maximum(conv_out, 0)
            # Global average pool over time: (b, H)
            pooled = relu_out.mean(axis=1)
            # Linear
            logits = pooled @ lin_w + lin_b             # (b, C)

            # Backward
            g_logits = softmax_grad(logits, yy)         # (b, C)
            g_lin_w = pooled.T @ g_logits + L2 * lin_w  # (H, C)
            g_lin_b = g_logits.sum(axis=0)              # (C,)
            g_pooled = g_logits @ lin_w.T               # (b, H)
            g_relu = g_pooled[:, None, :] / L           # (b, 1, H) broadcast over time
            g_relu = g_relu * (conv_out > 0)            # (b, 64, H)
            # g_conv_w: (H, K) = sum_b,t g_relu[b,t,h] * col[b,t,k]
            g_conv_w = np.einsum('bth,btk->hk', g_relu, col) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0,1))           # (H,)

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t = 0  # step counter per param group; use global step
            # Use a single global step for Adam
            if not hasattr(main, 'step'):
                main.step = 0
            main.step += 1
            t = main.step
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, H, C, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x434F4E56, d, H, C, K; float32 conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || K != 5 || C != 2 || H != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w  = conv_b + H;
    const float *lin_b  = lin_w  + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize: (byte - 127.5) / 127.5
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d with padding=2, stride=1, 8 filters, kernel=5
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h * K;
            float b = conv_b[h];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * H + h] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pool over time
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * H + h];
            pooled[h] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * lin_w[h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x); free(xnorm); free(conv_out); free(pooled); free(logits);
    return 0;
}
```