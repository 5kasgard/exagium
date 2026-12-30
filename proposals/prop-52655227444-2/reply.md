```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network). The anomalies (spike, level shift, frequency change) are local or global temporal patterns that independent per-position features miss. A single conv layer (8 filters, kernel 5) with global average pooling captures these at ~2.5k FLOPs/item. If dev accuracy does not exceed label-linear by >0.5%, the temporal inductive bias is insufficient for this quantization/noise level.
```
```python
"""label-tcn1: Tiny 1D CNN for fixed-size byte sequences. One conv layer (8 filters, kernel 5, padding 2),
ReLU, global average pooling, linear to 2 classes. Per-position input normalization via lookup table.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 8
KERNEL = 5
PADDING = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54434E31  # 'TCN1'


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization: compute mean, std on train
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # Build lookup table T[pos][byte] = (byte - mu[pos]) / sd[pos]
    T = np.empty((d, 256), dtype=np.float32)
    for pos in range(d):
        T[pos] = (np.arange(256, dtype=np.float32) - mu[pos]) / sd[pos]

    # Normalize training data
    Xn = T[np.arange(d), X.T].T  # (n, d)

    # Initialize conv weights: (num_filters, kernel)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Linear: (num_filters, C)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(x):
        # x: (B, d)
        # Conv: (B, d, NUM_FILTERS)
        B = x.shape[0]
        xp = np.pad(x, ((0, 0), (PADDING, PADDING)), mode='constant')  # (B, d+4)
        conv_out = np.zeros((B, d, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += xp[:, k:k+d] * W_conv[f, k]
        conv_out += b_conv
        h = np.maximum(conv_out, 0)  # ReLU
        # Global average pooling: (B, NUM_FILTERS)
        pooled = h.mean(axis=1)
        # Linear
        logits = pooled @ W_lin + b_lin
        return logits, h, pooled

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h, pooled = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)

            # Linear grads
            dW_lin = pooled.T @ g + L2 * W_lin
            db_lin = g.sum(axis=0)

            # Backprop through pooling: dpooled = g @ W_lin.T  (B, NUM_FILTERS)
            dpooled = g @ W_lin.T
            # Backprop through avg pool: dh = dpooled[:, None, :] / d  (B, d, NUM_FILTERS)
            dh = dpooled[:, None, :] / d
            # Backprop through ReLU
            dh *= (h > 0)

            # Conv grads
            xp = np.pad(xb, ((0, 0), (PADDING, PADDING)), mode='constant')
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL):
                    dW_conv[f, k] = np.sum(xp[:, k:k+d] * dh[:, :, f]) + L2 * W_conv[f, k]
                db_conv[f] = np.sum(dh[:, :, f])

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, NUM_FILTERS, KERNEL, C
    # T: float32[d][256]
    # W_conv: float32[NUM_FILTERS][KERNEL]
    # b_conv: float32[NUM_FILTERS]
    # W_lin: float32[NUM_FILTERS][C]
    # b_lin: float32[C]
    hdr = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL, C)
    out = hdr
    out += T.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Tiny 1D CNN: per-pos normalization (lookup), conv1d (8 filters, kernel 5, pad 2), ReLU,
 * global avg pool, linear to 2 classes. Output: argmax class per record. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int PAD = 2;
    long expected = 20L + 4L * ((long)d * 256 + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *W_conv = T + (long)d * 256;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize via lookup
        for (int j = 0; j < d; j++) {
            xn[j] = T[(long)j * 256 + xi[j]];
        }

        // Conv1d with padding=2
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * W_conv[(long)f * K + kk];
                }
                conv_out[(long)j * F + f] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * F + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_lin[(long)f * C + c];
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