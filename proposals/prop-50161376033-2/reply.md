```hypothesis
The anomaly types (spike, level shift, frequency change) are local temporal patterns.
A tiny 1D CNN with shared byte embeddings can detect these with fewer parameters and lower inference cost than a per-position linear model, while achieving higher accuracy.
If dev accuracy does not exceed label-linear by at least 0.5% or inference cost exceeds 2× label-linear, the approach fails.
```

```python
"""label-tcn1: Tiny 1D CNN with shared embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters (chosen on tuning split, then train on all)
E = 8          # embedding dimension
C1 = 16        # conv output channels
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (C1, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(C1, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, C1)) * math.sqrt(6.0 / (C1 + C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_x):
        # batch_x: (B, 64) uint8
        B = batch_x.shape[0]
        # Embedding lookup
        x_emb = emb[batch_x]  # (B, 64, E)
        # Conv1D with padding=1 (zero)
        conv_out = np.zeros((B, 64, C1), np.float32)
        for pos in range(64):
            for ki in range(K):
                src = pos + ki - 1
                if 0 <= src < 64:
                    conv_out[:, pos] += x_emb[:, src] @ conv_w[:, :, ki].T
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling
        pooled = conv_out.mean(axis=1)  # (B, C1)
        # Linear
        logits = pooled @ lin_w.T + lin_b  # (B, 2)
        return logits, x_emb, conv_out, pooled

    def backward(batch_x, batch_y, logits, x_emb, conv_out, pooled):
        B = batch_x.shape[0]
        # Softmax + cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), batch_y] -= 1.0
        probs /= B  # (B, 2)

        # Linear gradients
        grad_lin_w = probs.T @ pooled + L2 * lin_w
        grad_lin_b = probs.sum(axis=0)

        # Pooled gradient
        grad_pooled = probs @ lin_w  # (B, C1)

        # Conv_out gradient (after ReLU)
        grad_conv_out = np.zeros_like(conv_out)
        for pos in range(64):
            grad_conv_out[:, pos] = grad_pooled / 64.0
        grad_conv_out[conv_out == 0] = 0  # ReLU derivative

        # Conv weight and bias gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv_out.sum(axis=(0,1))
        for pos in range(64):
            for ki in range(K):
                src = pos + ki - 1
                if 0 <= src < 64:
                    grad_conv_w[:, :, ki] += grad_conv_out[:, pos].T @ x_emb[:, src]

        # Embedding gradients
        grad_emb = np.zeros_like(emb)
        for pos in range(64):
            for ki in range(K):
                src = pos + ki - 1
                if 0 <= src < 64:
                    # grad_emb[batch_x[:, src]] += grad_conv_out[:, pos] @ conv_w[:, :, ki]
                    np.add.at(grad_emb, batch_x[:, src], grad_conv_out[:, pos] @ conv_w[:, :, ki])

        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            logits, x_emb, conv_out, pooled = forward(bx)
            grads = backward(bx, by, logits, x_emb, conv_out, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, C1, C, K
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, E, C1, C, K)
    # Order: emb[256*E], conv_w[C1*E*K], conv_b[C1], lin_w[C*C1], lin_b[C]
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1) per record. */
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C1 = hd[3], C = hd[4], K = hd[5];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24
        + 4L * (256 * E)
        + 4L * (C1 * E * K)
        + 4L * C1
        + 4L * (C * C1)
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + C1 * E * K;
    const float *lin_w = conv_b + C1;
    const float *lin_b = lin_w + C * C1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * C1 * sizeof(float));
    float *pooled = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < 64; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // Conv1D with padding=1 (zero)
        memset(conv_out, 0, 64 * C1 * sizeof(float));
        for (int p = 0; p < 64; p++) {
            for (int ki = 0; ki < K; ki++) {
                int src = p + ki - 1;
                if (src >= 0 && src < 64) {
                    const float *xsrc = x_emb + src * E;
                    for (int c = 0; c < C1; c++) {
                        const float *kw = conv_w + (c * E * K + ki * E);
                        float sum = 0.0f;
                        for (int e = 0; e < E; e++) sum += xsrc[e] * kw[e];
                        conv_out[p * C1 + c] += sum;
                    }
                }
            }
        }
        // Add bias and ReLU
        for (int p = 0; p < 64; p++) {
            for (int c = 0; c < C1; c++) {
                float v = conv_out[p * C1 + c] + conv_b[c];
                conv_out[p * C1 + c] = v > 0.0f ? v : 0.0f;
            }
        }

        // Global average pooling
        for (int c = 0; c < C1; c++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += conv_out[p * C1 + c];
            pooled[c] = sum / 64.0f;
        }

        // Linear layer
        for (int cl = 0; cl < C; cl++) {
            float sum = lin_b[cl];
            for (int c = 0; c < C1; c++) sum += pooled[c] * lin_w[cl * C1 + c];
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```