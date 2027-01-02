```hypothesis
We propose a tiny 1D CNN family "cnn1d" that exploits local temporal structure in the 64‑sample windows.
One convolutional layer (16 filters, width 5, padding 2) captures spikes, level shifts and frequency changes;
global average pooling gives translation‑invariant features; a final linear layer produces the two logits.
This should beat the linear baseline (≈0.97) by modeling short‑range dependencies while staying extremely
lightweight (~260 parameters, well under 10k instructions/item). Failure is dev accuracy ≤ label‑linear or cost > 10k.
```

```python
"""cnn1d family: 1D CNN for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per‑position z‑score -> Conv1d(1,16,k=5,pad=2) -> ReLU -> GlobalAvgPool -> Linear(16,2).
Deterministic (seed 1), Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little‑endian):
  magic=0x434E4E31 ('CNN1'), d=64, C=2, K=16, ksize=5
  float32 mean[d], std[d]
  float32 conv_w[K][ksize], conv_b[K]
  float32 lin_w[C][K], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
K, KSIZE = 16, 5          # 16 filters, kernel size 5
PAD = KSIZE // 2          # padding=2 to keep length 64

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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per‑position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X.astype(np.float32) - mean) / std)[:, None, :]   # (n, 1, 64)

    # initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / KSIZE), (K, KSIZE)).astype(np.float32)   # He init
    conv_b = np.zeros(K, np.float32)
    lin_w  = rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 1, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            # convolution with padding=2
            x_pad = np.pad(x, ((0,0),(0,0),(PAD,PAD)), mode='constant')   # (B,1,64+4)
            conv_out = np.zeros((B, K, 64), np.float32)
            for k in range(K):
                for i in range(64):
                    conv_out[:, k, i] = conv_b[k] + np.dot(x_pad[:, 0, i:i+KSIZE], conv_w[k])
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=2)                    # (B, K)
            logits = pool @ lin_w.T + lin_b             # (B, 2)

            # softmax cross‑entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                     # (B, 2)

            # backward
            grad_lin_w = grad_logits.T @ pool + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w              # (B, K)

            # global avg pool gradient: divide by 64 and broadcast
            grad_relu = grad_pool[:, :, None] / 64.0     # (B, K, 1) -> will broadcast to (B, K, 64)
            grad_relu = np.repeat(grad_relu, 64, axis=2)
            grad_relu *= (conv_out > 0)

            # convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                grad_conv_b[k] = grad_relu[:, k, :].sum()
                for i in range(64):
                    grad_conv_w[k] += (grad_relu[:, k, i][:, None] * x_pad[:, 0, i:i+KSIZE]).sum(axis=0)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, K, KSIZE)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            lin_w.tobytes() + lin_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], KSIZE = hd[4];
    if (d != 64 || C != 2 || K != 16 || KSIZE != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * (2*d + K*KSIZE + K + C*K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + K * KSIZE;
    const float *lin_w  = conv_b + K;
    const float *lin_b  = lin_w  + C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xnorm[64];
    float conv_out[16][64];
    float pool[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution with padding=2
        for (int f = 0; f < K; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KSIZE; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * conv_w[f * KSIZE + kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += conv_out[f][t];
            pool[f] = s / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < K; f++) s += pool[f] * lin_w[c * K + f];
            logits[c] = s;
        }

        // argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```