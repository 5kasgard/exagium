```hypothesis
Family: label-conv1d. A tiny 1D CNN (kernel=3, 8 filters, ReLU, global average pooling, linear) exploits local temporal structure in the 64-sample sinusoids. Anomalies (spike, level shift, frequency change) create distinctive local patterns that a linear per-position model misses. The model adds only ~1k multiply-adds per item, keeping inference fast. If dev accuracy does not exceed label-linear by >0.5%, the extra complexity is not justified.
```

```python
"""label-conv1d: tiny 1D CNN for 64-sample ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, valid) -> ReLU -> GlobalAvgPool -> Dense(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=ceil(600000/n). Exports weights as flat binary."""
import json, math, struct, sys

import numpy as np

KERNEL = 3
FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES = 1, 3e-3, 1e-4, 64, 600000
MAGIC = 0x434F4E56  # "CONV"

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
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    rng = np.random.default_rng(SEED)

    # per-position z-score (ordinal only per card)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = ((X.astype(np.float32) - mean) * inv_std).astype(np.float32)   # (N, d)

    # Conv1D valid: output length L = d - KERNEL + 1 = 62
    L = d - KERNEL + 1
    # weights
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_dense = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(100, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                 # (B, d)
            yy = y[idx]
            B = z.shape[0]

            # forward
            # conv: (B, L, FILTERS)
            conv_out = np.zeros((B, L, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += z[:, k:k+L] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            h = np.maximum(conv_out, 0)                 # ReLU
            pool = h.mean(axis=1)                       # (B, FILTERS)
            logits = pool @ W_dense + b_dense           # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)          # (B, C)

            # backprop dense
            grad_W_dense = pool.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T                   # (B, FILTERS)

            # backprop ReLU
            grad_h = grad_pool[:, None, :] * (h > 0)              # (B, L, FILTERS)

            # backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_W_conv[f, k] = np.sum(z[:, k:k+L] * grad_h[:, :, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = grad_h[:, :, f].sum()

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                t += 1
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic=0x434F4E56, d, kernel, filters, classes
 *   float mean[d], inv_std[d]
 *   float W_conv[filters][kernel], b_conv[filters]
 *   float W_dense[filters][classes], b_dense[classes] */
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
    int d = hd[1], kernel = hd[2], filters = hd[3], C = hd[4];
    int L = d - kernel + 1;
    long expected = 20L + 4L * (2L * d + (long)filters * kernel + filters + (long)filters * C + C);
    if (C != 2 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + (long)filters * kernel;
    const float *W_dense = b_conv + filters;
    const float *b_dense = W_dense + (long)filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L * filters);
    float *pool = malloc(sizeof(float) * filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) * inv_std[j];

        // conv + ReLU
        for (int f = 0; f < filters; f++) {
            const float *wf = W_conv + f * kernel;
            float b = b_conv[f];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) sum += z[l + kk] * wf[kk];
                conv_out[f * L + l] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < filters; f++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += conv_out[f * L + l];
            pool[f] = sum / L;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < filters; f++) sum += pool[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```