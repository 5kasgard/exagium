```hypothesis
The anomaly types (spike, level shift, frequency change) are local or global temporal patterns that a linear per-position model cannot capture well. A tiny 1D CNN with 8 filters of kernel size 5, global max pooling, and a linear head can detect these patterns with few parameters. It should beat label-linear on dev accuracy (>0.5% gain) while keeping inference cost low (~3k FLOPs/item). If dev accuracy does not improve over label-linear, the CNN's inductive bias is mismatched.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score -> conv1d(8 filters, kernel=5, padding='same', ReLU) -> global max pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  int32 magic=0x434E4E31, d, K, kernel, C
  float32 mean[d], std[d]
  float32 conv_W[K][kernel], conv_b[K]
  float32 lin_W[C][K], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

K = 8
KERNEL = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # padding for 'same'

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL == 5

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float64) - mu) / sd  # (n, d)

    # parameters
    # conv_W: (K, kernel), conv_b: (K,)
    # lin_W: (C, K), lin_b: (C,)
    conv_W = (rng.uniform(-1, 1, (K, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_W = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def forward(z):  # z: (batch, d) float32
        # conv1d with padding='same'
        batch = z.shape[0]
        # pad
        zp = np.pad(z, ((0,0),(PAD,PAD)), mode='constant')  # (batch, d+2*pad)
        # convolve
        out = np.zeros((batch, d, K), np.float32)
        for k in range(K):
            for offset in range(KERNEL):
                out[:, :, k] += zp[:, offset:offset+d] * conv_W[k, offset]
        out += conv_b
        np.maximum(out, 0, out=out)  # ReLU
        # global max pool over time
        pooled = out.max(axis=1)  # (batch, K)
        # linear
        logits = pooled @ lin_W.T + lin_b
        return logits, pooled, out

    def softmax_grad(logits, yy):
        # logits: (batch, C)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Xn[idx].astype(np.float32)
            yy = y[idx]
            logits, pooled, conv_out = forward(z)
            g = softmax_grad(logits, yy)  # (batch, C)

            # gradients
            # linear
            grad_lin_W = g.T @ pooled + L2 * lin_W
            grad_lin_b = g.sum(axis=0)
            # backprop to pooled
            g_pooled = g @ lin_W  # (batch, K)
            # backprop through max pool: only the max position gets gradient
            # conv_out: (batch, d, K), pooled: (batch, K)
            # find argmax per batch and filter
            max_pos = conv_out.argmax(axis=1)  # (batch, K)
            g_conv = np.zeros_like(conv_out)
            for b in range(g_pooled.shape[0]):
                for k in range(K):
                    g_conv[b, max_pos[b, k], k] = g_pooled[b, k]
            # ReLU backprop
            g_conv[conv_out <= 0] = 0
            # conv_W and conv_b gradients
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = g_conv.sum(axis=(0,1))
            zp = np.pad(z, ((0,0),(PAD,PAD)), mode='constant')
            for k in range(K):
                for offset in range(KERNEL):
                    grad_conv_W[k, offset] = np.sum(zp[:, offset:offset+d] * g_conv[:, :, k]) + L2 * conv_W[k, offset]

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, KERNEL, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_W.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d=64 bytes. Output: one byte class (0 or 1).
 * Weights format: see train.py. */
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
    int d = hd[1], K = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || K != 8 || kernel != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = kernel / 2;
    long expected = 20 + 4L * (2L*d + (long)K*kernel + K + (long)C*K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * kernel;
    const float *lin_W = conv_b + K;
    const float *lin_b = lin_W + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float normalized[64];
    float conv_out[64][8];  // [pos][filter]
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            normalized[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding='same'
        for (int kk = 0; kk < K; kk++) {
            float bias = conv_b[kk];
            for (int pos_i = 0; pos_i < d; pos_i++) {
                float sum = bias;
                for (int offset = 0; offset < kernel; offset++) {
                    int idx = pos_i + offset - pad;
                    if (idx >= 0 && idx < d) {
                        sum += conv_W[kk * kernel + offset] * normalized[idx];
                    }
                }
                conv_out[pos_i][kk] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // global max pool
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int pos_i = 0; pos_i < d; pos_i++) {
                if (conv_out[pos_i][kk] > mx) mx = conv_out[pos_i][kk];
            }
            pooled[kk] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += lin_W[c * K + kk] * pooled[kk];
            }
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```