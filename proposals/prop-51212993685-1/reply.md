```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) with weight sharing across time captures local temporal patterns (spikes, level shifts, frequency changes) that a position-wise linear model misses, while using far fewer parameters (~68 vs ~32k) to avoid overfitting on 4000 samples. If dev accuracy does not exceed label-linear, or inference cost exceeds 2× label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50
H = 8
K = 5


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
    C = card["classes"]
    assert C == 2

    X = X_bytes.astype(np.float32)
    mean = float(X.mean())
    std = float(X.std() + 1e-8)
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)

    W_conv = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_lin = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        b = X_batch.shape[0]
        X_pad = np.pad(X_batch, ((0, 0), (2, 2)), mode='constant')
        conv_out = np.zeros((b, 64, H), np.float32)
        for h in range(H):
            for k in range(K):
                conv_out[:, :, h] += W_conv[h, k] * X_pad[:, k:k + 64]
            conv_out[:, :, h] += b_conv[h]
        hidden = np.maximum(conv_out, 0)
        pooled = hidden.mean(axis=1)
        logits = pooled @ W_lin + b_lin
        return logits, hidden, pooled

    def softmax_grad(logits, y_batch):
        b = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]

            logits, hidden, pooled = forward(X_batch)
            g = softmax_grad(logits, y_batch)

            grad_W_lin = pooled.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)

            grad_pooled = g @ W_lin.T
            grad_hidden = grad_pooled[:, None, :] / 64.0
            grad_hidden *= (hidden > 0)

            X_pad = np.pad(X_batch, ((0, 0), (2, 2)), mode='constant')
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for h in range(H):
                for k in range(K):
                    grad_W_conv[h, k] = np.sum(grad_hidden[:, :, h] * X_pad[:, k:k + 64]) + L2 * W_conv[h, k]
                grad_b_conv[h] = np.sum(grad_hidden[:, :, h])

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", 0x434F4E56, d, H, C, K)
    out += np.array([mean, std], dtype=np.float32).tobytes()
    out += W_conv.astype(np.float32).tobytes()
    out += b_conv.astype(np.float32).tobytes()
    out += W_lin.astype(np.float32).tobytes()
    out += b_lin.astype(np.float32).tobytes()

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
    if (d != 64 || H != 8 || C != 2 || K != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 8 + (long)H * K * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *W_conv = ptr; ptr += H * K;
    const float *b_conv = ptr; ptr += H;
    const float *W_lin = ptr; ptr += H * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float X_pad[68];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            X_pad[j + 2] = (xi[j] - mean) / std;
        }
        X_pad[0] = X_pad[1] = 0.0f;
        X_pad[66] = X_pad[67] = 0.0f;

        for (int h = 0; h < H; h++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[h];
                for (int kk = 0; kk < K; kk++) {
                    sum += W_conv[h * K + kk] * X_pad[t + kk];
                }
                conv_out[t][h] = sum > 0 ? sum : 0.0f;
            }
        }

        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][h];
            pooled[h] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * W_lin[h * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```