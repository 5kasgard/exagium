```hypothesis
Family: label-cnn1d (1D CNN with global average pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D convolution can detect better than a linear model on per-position features. A tiny CNN (8 filters, kernel 3) adds only ~50 parameters and ~1.5k multiply-adds per item, keeping CPU cost low.  
Failure sign: If dev accuracy does not exceed label-linear by at least 0.5% or inference cost exceeds 2x label-linear, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Input (64,) -> normalize per position -> Conv1D(8 filters, kernel=3, padding=1) -> ReLU
-> GlobalAveragePool -> Linear(2) -> Softmax. Trained with Adam (lr=1e-3, L2=1e-4), batch 64, 100 epochs.
Exports: magic, d, nf, ks, C; float32 mean[d], std[d], conv_w[nf*ks], conv_b[nf], fc_w[nf*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
NF, KS = 8, 3  # number of filters, kernel size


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
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization
    rng = np.random.default_rng(SEED)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (n, d)

    # Parameters
    conv_w = (rng.uniform(-1, 1, (NF, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    fc_w = (rng.uniform(-1, 1, (NF, C)) * math.sqrt(6.0 / NF)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x_batch):
        # x_batch: (b, d)
        b = x_batch.shape[0]
        # Conv1D with padding=1
        # Output shape (b, d, NF)
        conv_out = np.zeros((b, d, NF), np.float32)
        for f in range(NF):
            for k in range(KS):
                pos = k - 1  # -1, 0, 1
                if pos == -1:
                    src = np.pad(x_batch[:, :-1], ((0,0),(1,0)), mode='constant')
                elif pos == 1:
                    src = np.pad(x_batch[:, 1:], ((0,0),(0,1)), mode='constant')
                else:
                    src = x_batch
                conv_out[:, :, f] += src * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pool_out = relu_out.mean(axis=1)  # (b, NF)
        # Linear
        logits = pool_out @ fc_w + fc_b  # (b, C)
        return logits, pool_out, relu_out, conv_out

    def backward(x_batch, y_batch, logits, pool_out, relu_out, conv_out):
        b = x_batch.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b  # (b, C)

        # fc gradients
        grad_fc_w = pool_out.T @ probs + L2 * fc_w  # (NF, C)
        grad_fc_b = probs.sum(axis=0)               # (C,)

        # Pooling gradient: (b, NF)
        grad_pool = probs @ fc_w.T

        # ReLU gradient
        grad_relu = grad_pool[:, None, :] * (conv_out > 0)  # (b, d, NF)

        # Conv gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        # We don't need input gradient for first layer (no further layers)
        for f in range(NF):
            for k in range(KS):
                pos = k - 1
                if pos == -1:
                    src = np.pad(x_batch[:, :-1], ((0,0),(1,0)), mode='constant')
                elif pos == 1:
                    src = np.pad(x_batch[:, 1:], ((0,0),(0,1)), mode='constant')
                else:
                    src = x_batch
                grad_conv_w[f, k] = np.sum(src * grad_relu[:, :, f]) + L2 * conv_w[f, k]
            grad_conv_b[f] = np.sum(grad_relu[:, :, f])

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool_out, relu_out, conv_out = forward(xb)
            grads = backward(xb, yb, logits, pool_out, relu_out, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, NF, KS, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || KS != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    // Expected size: header(20) + mean[d] + std[d] + conv_w[NF*KS] + conv_b[NF] + fc_w[NF*C] + fc_b[C]
    long expected = 20 + 4L * (2*d + NF*KS + NF + NF*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *conv_w = ptr; ptr += NF * KS;
    float *conv_b = ptr; ptr += NF;
    float *fc_w = ptr; ptr += NF * C;
    float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * NF * sizeof(float));
    float *pool = malloc(NF * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=1
        for (int f = 0; f < NF; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < KS; kk++) {
                    int idx = j + kk - 1; // -1, 0, 1
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    acc += val * conv_w[f * KS + kk];
                }
                conv_out[j * NF + f] = acc;
            }
        }

        // ReLU + Global average pooling
        for (int f = 0; f < NF; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * NF + f];
                if (v < 0) v = 0.0f;
                sum += v;
            }
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < NF; f++) {
                acc += pool[f] * fc_w[f * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```