```hypothesis
Family: label-cnn1d (1D convolutional net with two 3×3 conv layers, 8 filters each, global average pooling, linear head).
Why: The input is a 64-sample time series (noisy sinusoid) with anomalies that are local (spike), step-like (level shift), or spectral (frequency change). Small 1D convolutions capture such local temporal patterns better than per-position linear weights, while staying extremely small (~250 params) and fast. Global pooling makes the model translation-invariant to anomaly position within the window.
Failure signal: If dev accuracy ≤ label-linear (≈90%) or CPU cost per item exceeds label-linear by >2×, the family does not justify its complexity.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> z-score per position -> Conv1d(1,8,k=3,pad=1) -> ReLU -> Conv1d(8,8,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Deterministic (seed=1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(30, ceil(600000/n)).
Weights format (little-endian):
  magic=0x434E4E31, d=64, F1=8, F2=8, K=3, C=2
  mean[d], std[d] (float32)
  W1[F1,K], b1[F1]
  W2[F2,F1,K], b2[F2]
  W3[F2,C], b3[C]
All float32.
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 30
MAGIC = 0x434E4E31  # 'CNN1'
F1, F2, K = 8, 8, 3
PAD = K // 2
C = 2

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[..., None]  # (n, d, 1)

    # He init for conv layers
    W1 = (rng.normal(0, math.sqrt(2.0 / (1 * K)), (F1, K)).astype(np.float32))
    b1 = np.zeros(F1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / (F1 * K)), (F2, F1, K)).astype(np.float32))
    b2 = np.zeros(F2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / F2), (F2, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x, W, b):  # x:(n,d,cin), W:(cout,cin,k), b:(cout,) -> (n,d,cout)
        n, d, cin = x.shape
        cout, _, k = W.shape
        pad = k // 2
        xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
        out = np.zeros((n, d, cout), np.float32)
        for i in range(k):
            out += xp[:, i:i+d, :, None] * W[None, None, :, :, i]
        out += b
        return out

    def relu(x): return np.maximum(x, 0)

    def forward(x):
        h = relu(conv1d(x, W1, b1))
        h = relu(conv1d(h, W2, b2))
        h = h.mean(axis=1)  # global avg pool (n, F2)
        logits = h @ W3 + b3
        return logits, h

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        p = e / e.sum(axis=1, keepdims=True)
        p[np.arange(len(y)), y] -= 1.0
        return p / len(y)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = loss_grad(logits, yb)  # (b, C)

            # backprop
            # linear
            gW3 = h.T @ g + L2 * W3
            gb3 = g.sum(0)
            gh = g @ W3.T  # (b, F2)

            # pool: gradient distributes equally
            gh = gh[:, None, :] / d  # (b, 1, F2) -> broadcast to (b, d, F2)

            # conv2
            h1 = relu(conv1d(xb, W1, b1))  # (b, d, F1)
            a2 = conv1d(h1, W2, b2)
            mask2 = (a2 > 0).astype(np.float32)
            g2 = gh * mask2  # (b, d, F2)

            gW2 = np.zeros_like(W2)
            for i in range(K):
                gW2 += (h1[:, None, :, :, None] * g2[:, :, None, :, None]).sum(axis=(0,1))  # (F1, F2, K) -> transpose
            gW2 = gW2.transpose(1,0,2) + L2 * W2
            gb2 = g2.sum(axis=(0,1))

            # conv1
            gh1 = np.zeros_like(h1)
            for i in range(K):
                gh1 += g2 @ W2[:, :, i].T  # (b, d, F1)
            mask1 = (conv1d(xb, W1, b1) > 0).astype(np.float32)
            g1 = gh1 * mask1

            gW1 = np.zeros_like(W1)
            for i in range(K):
                gW1 += (xb[:, None, :, :, None] * g1[:, :, None, :, None]).sum(axis=(0,1))
            gW1 = gW1.transpose(1,0,2) + L2 * W1
            gb1 = g1.sum(axis=(0,1))

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<6i", MAGIC, d, F1, F2, K, C)
    out += mu.tobytes() + sd.tobytes()
    out += W1.tobytes() + b1.tobytes()
    out += W2.tobytes() + b2.tobytes()
    out += W3.tobytes() + b3.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, F1=8, F2=8, K=3, C=2
 *   float32 mean[d], std[d]
 *   float32 W1[F1][K], b1[F1]
 *   float32 W2[F2][F1][K], b2[F2]
 *   float32 W3[F2][C], b3[C]
 * All arrays contiguous, row-major.
 */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F1 = hd[2], F2 = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || F1 != 8 || F2 != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K / 2;
    size_t expected = 24
        + 2L * d * 4
        + (long)F1 * K * 4 + (long)F1 * 4
        + (long)F2 * F1 * K * 4 + (long)F2 * 4
        + (long)F2 * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W1 = p; p += (long)F1 * K;
    const float *b1 = p; p += F1;
    const float *W2 = p; p += (long)F2 * F1 * K;
    const float *b2 = p; p += F2;
    const float *W3 = p; p += (long)F2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf  = malloc(sizeof(float) * d);
    float *conv1   = malloc(sizeof(float) * d * F1);
    float *conv2   = malloc(sizeof(float) * d * F2);
    float *pool    = malloc(sizeof(float) * F2);
    float *logits  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1: (d,1) -> (d,F1), kernel K, padding=1
        for (int f = 0; f < F1; f++) {
            const float *w = W1 + f * K;
            float bias = b1[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * w[kk];
                }
                conv1[j * F1 + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // conv2: (d,F1) -> (d,F2)
        for (int f = 0; f < F2; f++) {
            const float *w = W2 + (long)f * F1 * K;
            float bias = b2[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) {
                        const float *in_row = conv1 + idx * F1;
                        for (int c = 0; c < F1; c++) sum += in_row[c] * w[c * K + kk];
                    }
                }
                conv2[j * F2 + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F2; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv2[j * F2 + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int f = 0; f < F2; f++) sum += pool[f] * W3[(long)f * C + c];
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