```hypothesis
Family: label-cnn1d - a tiny 1D CNN with two convolutional layers (8 filters each, kernel 3), global average pooling, and linear classifier. Why: anomalies are temporal patterns (spikes, level shifts, frequency changes) that local convolutions detect better than per-position linear models. The model has ~500 parameters, trains in seconds, and infers in ~2000 cycles/item. Failure: if dev accuracy <= label-linear, the CNN overfits or the signal is too noisy for learned filters.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F1, K1 = 8, 3
F2, K2 = 8, 3
CLASSES = 2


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
    n, d = X_bytes.shape
    assert d == 64

    # per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = rng.normal(0, math.sqrt(2.0 / (K1)), (F1, K1)).astype(np.float32)
    b1 = np.zeros(F1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / (F1 * K2)), (F2, F1, K2)).astype(np.float32)
    b2 = np.zeros(F2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / F2), (CLASSES, F2)).astype(np.float32)
    b3 = np.zeros(CLASSES, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        b = X_batch.shape[0]
        # conv1
        out1 = np.zeros((b, 62, F1), np.float32)
        for i in range(62):
            for f in range(F1):
                out1[:, i, f] = np.dot(X_batch[:, i:i+K1], W1[f]) + b1[f]
        out1 = np.maximum(out1, 0)
        # conv2
        out2 = np.zeros((b, 60, F2), np.float32)
        for i in range(60):
            for f2 in range(F2):
                s = b2[f2]
                for f1 in range(F1):
                    s += np.dot(out1[:, i:i+K2, f1], W2[f2, f1])
                out2[:, i, f2] = s
        out2 = np.maximum(out2, 0)
        # global avg pool
        pooled = out2.mean(axis=1)
        # linear
        logits = pooled @ W3.T + b3
        return logits, out1, out2, pooled

    def loss_grad(logits, y_batch):
        b = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b
        return probs

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, out1, out2, pooled = forward(X_batch)
            dlogits = loss_grad(logits, y_batch)

            # backward linear
            dW3 = dlogits.T @ pooled
            db3 = dlogits.sum(axis=0)
            dpooled = dlogits @ W3

            # backward global avg pool
            dout2 = np.repeat(dpooled[:, None, :] / 60.0, 60, axis=1)
            dout2[out2 <= 0] = 0

            # backward conv2
            dW2 = np.zeros_like(W2)
            db2 = np.zeros_like(b2)
            dout1 = np.zeros_like(out1)
            for f2 in range(F2):
                for i in range(60):
                    db2[f2] += dout2[:, i, f2].sum()
                    for f1 in range(F1):
                        dW2[f2, f1] += (dout2[:, i, f2][:, None] * out1[:, i:i+K2, f1]).sum(axis=0)
                        dout1[:, i:i+K2, f1] += dout2[:, i, f2][:, None] * W2[f2, f1]
            dout1[out1 <= 0] = 0

            # backward conv1
            dW1 = np.zeros_like(W1)
            db1 = np.zeros_like(b1)
            for f in range(F1):
                for i in range(62):
                    db1[f] += dout1[:, i, f].sum()
                    dW1[f] += (dout1[:, i, f][:, None] * X_batch[:, i:i+K1]).sum(axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<7i", magic, d, F1, K1, F2, K2, CLASSES)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F1 = hd[2], K1 = hd[3], F2 = hd[4], K2 = hd[5], C = hd[6];
    if (d != 64 || F1 != 8 || K1 != 3 || F2 != 8 || K2 != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 28 + 4L * d * 2 + 4L * (F1 * K1 + F1 + F2 * F1 * K2 + F2 + C * F2 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 7);
    float *std = mean + d;
    float *W1 = std + d;
    float *b1 = W1 + F1 * K1;
    float *W2 = b1 + F1;
    float *b2 = W2 + F2 * F1 * K2;
    float *W3 = b2 + F2;
    float *b3 = W3 + C * F2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float in[64];
    float conv1[62][8];
    float conv2[60][8];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            in[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int t = 0; t < 62; t++) {
            for (int f = 0; f < F1; f++) {
                float sum = b1[f];
                for (int kk = 0; kk < K1; kk++) {
                    sum += in[t + kk] * W1[f * K1 + kk];
                }
                conv1[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int t = 0; t < 60; t++) {
            for (int f2 = 0; f2 < F2; f2++) {
                float sum = b2[f2];
                for (int f1 = 0; f1 < F1; f1++) {
                    for (int kk = 0; kk < K2; kk++) {
                        sum += conv1[t + kk][f1] * W2[(f2 * F1 + f1) * K2 + kk];
                    }
                }
                conv2[t][f2] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f2 = 0; f2 < F2; f2++) {
            float sum = 0.0f;
            for (int t = 0; t < 60; t++) sum += conv2[t][f2];
            pooled[f2] = sum / 60.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int f2 = 0; f2 < F2; f2++) {
                sum += pooled[f2] * W3[c * F2 + f2];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```