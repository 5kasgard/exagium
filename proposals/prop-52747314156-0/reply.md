```hypothesis
Family: label-conv1d – a tiny 1D convolutional network with weight sharing across time.
Why: The anomalies (spike, level shift, frequency change) are local or global deviations from a smooth sinusoidal pattern. A conv1D layer (kernel=3, 8 channels) can learn high-pass, DC, and frequency-sensitive filters that generalize across the 64 positions, while the embedding+pooling+dense head stays small. This inductive bias should beat the position-wise linear model (label-linear) on accuracy at similar CPU cost.
Failure signal: If dev accuracy does not exceed label-linear by >0.5%, the convolutional structure is not capturing useful invariances for this quantization level.
```
```python
"""label-conv1d: 1D convolutional anomaly detector.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position byte embedding (D=8) -> conv1d (kernel=3, C_out=8, ReLU) -> global avg pool -> dense (2 classes).
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D = 8          # embedding dimension
C_OUT = 8      # conv output channels
KERNEL = 3     # fixed kernel size

MAGIC = 0x434E5631  # "CNV1" little-endian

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

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    E = (rng.normal(0, 1, (d, 256, D)) * math.sqrt(2.0 / 256)).astype(np.float32)
    W_conv = (rng.normal(0, 1, (C_OUT, KERNEL, D)) * math.sqrt(2.0 / (KERNEL * D))).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    W_dense = (rng.normal(0, 1, (C_OUT, C)) * math.sqrt(2.0 / C_OUT)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [E, W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            # Embeddings: (B, d, D)
            emb = E[np.arange(d), Xb.T].transpose(1, 0, 2)
            # Pad for conv (zero padding)
            pad_emb = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, D)
            # Conv1D
            conv = np.zeros((B, d, C_OUT), np.float32)
            for f in range(C_OUT):
                w = W_conv[f]  # (3, D)
                conv[:, :, f] = (pad_emb[:, 0:d] * w[0] + pad_emb[:, 1:d+1] * w[1] + pad_emb[:, 2:d+2] * w[2]).sum(axis=2)
            conv += b_conv
            # ReLU
            conv_relu = np.maximum(conv, 0)
            # Global average pool
            pool = conv_relu.mean(axis=1)  # (B, C_OUT)
            # Dense
            logits = pool @ W_dense + b_dense  # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)

            # Backward
            # Dense
            dW_dense = pool.T @ dlogits + L2 * W_dense
            db_dense = dlogits.sum(axis=0)
            dpool = dlogits @ W_dense.T  # (B, C_OUT)

            # Pooling -> conv_relu
            dconv_relu = dpool[:, None, :] / d  # (B, 1, C_OUT)
            # ReLU
            dconv = dconv_relu * (conv > 0)

            # Conv weights and bias
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(C_OUT):
                df = dconv[:, :, f]  # (B, d)
                db_conv[f] = df.sum()
                dW_conv[f, 0] = (df[:, :, None] * pad_emb[:, 0:d]).sum(axis=(0,1))
                dW_conv[f, 1] = (df[:, :, None] * pad_emb[:, 1:d+1]).sum(axis=(0,1))
                dW_conv[f, 2] = (df[:, :, None] * pad_emb[:, 2:d+2]).sum(axis=(0,1))
            dW_conv += L2 * W_conv

            # Embeddings gradient
            d_pad_emb = np.zeros_like(pad_emb)
            for f in range(C_OUT):
                df = dconv[:, :, f]  # (B, d)
                w = W_conv[f]
                d_pad_emb[:, 0:d]   += df[:, :, None] * w[0]
                d_pad_emb[:, 1:d+1] += df[:, :, None] * w[1]
                d_pad_emb[:, 2:d+2] += df[:, :, None] * w[2]
            demb = d_pad_emb[:, 1:d+1]  # (B, d, D)

            dE = np.zeros_like(E)
            for j in range(d):
                np.add.at(dE[j], Xb[:, j], demb[:, j])
            dE += L2 * E

            grads = [dE, dW_conv, db_conv, dW_dense, db_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: E (d,256,D), W_conv (C_OUT,3,D), b_conv (C_OUT), W_dense (C_OUT,C), b_dense (C)
    total_floats = d*256*D + C_OUT*3*D + C_OUT + C_OUT*C + C
    expected_bytes = 20 + 4 * total_floats
    out = struct.pack("<5i", MAGIC, d, D, C_OUT, C)
    out += E.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    assert len(out) == expected_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C_OUT = hd[3], C = hd[4];
    if (d != 64 || D != 8 || C_OUT != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long total_floats = (long)d * 256 * D + (long)C_OUT * 3 * D + C_OUT + (long)C_OUT * C + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += (long)d * 256 * D;
    const float *W_conv = p; p += (long)C_OUT * 3 * D;
    const float *b_conv = p; p += C_OUT;
    const float *W_dense = p; p += (long)C_OUT * C;
    const float *b_dense = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float emb[64][8];
    float pad_emb[66][8];
    float conv[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            for (int c = 0; c < D; c++) emb[j][c] = e[c];
        }

        // Zero padding
        for (int c = 0; c < D; c++) pad_emb[0][c] = pad_emb[65][c] = 0.0f;
        for (int j = 0; j < d; j++) for (int c = 0; c < D; c++) pad_emb[j+1][c] = emb[j][c];

        // Conv1D + ReLU
        for (int f = 0; f < C_OUT; f++) {
            const float *w = W_conv + ((long)f * 3 + 0) * D;
            const float *w1 = W_conv + ((long)f * 3 + 1) * D;
            const float *w2 = W_conv + ((long)f * 3 + 2) * D;
            float bias = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int c = 0; c < D; c++) {
                    sum += pad_emb[j][c] * w[c];
                    sum += pad_emb[j+1][c] * w1[c];
                    sum += pad_emb[j+2][c] * w2[c];
                }
                conv[j][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < C_OUT; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv[j][f];
            pool[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < C_OUT; f++) sum += pool[f] * W_dense[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```