```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that per-byte logistic regression cannot capture. A tiny 1D CNN with shared filters learns local temporal features; global pooling gives translation invariance; the whole model is ~1k parameters and ~3k FLOPs/item.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split, then trained on all 4000)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
KERNEL = 3
FILTERS = 16  # H in the weight file

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-scoring on full training set (deterministic)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # Pad for conv1d with padding=1 (keep length d)
    Xp = np.pad(Xn, ((0, 0), (1, 1)), mode='constant')   # (n, d+2)

    rng = np.random.default_rng(SEED)
    # Conv weights: (KERNEL, 1, FILTERS) -> (KERNEL, FILTERS)
    Wc = (rng.uniform(-1, 1, (KERNEL, FILTERS)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # Linear: (FILTERS, C)
    Wl = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xp[idx]                 # (b, d+2)
            yb = y[idx]
            # Conv1d: (b, d, FILTERS)
            conv_out = np.zeros((len(idx), d, FILTERS), np.float32)
            for k in range(KERNEL):
                conv_out += xb[:, k:k+d, None] * Wc[k, None, :]
            conv_out += bc
            relu = np.maximum(conv_out, 0)
            # Global average pooling
            gap = relu.mean(axis=1)      # (b, FILTERS)
            logits = gap @ Wl + bl       # (b, C)
            g = softmax_grad(logits, yb)  # (b, C)
            # Backprop
            grad_Wl = gap.T @ g + L2 * Wl
            grad_bl = g.sum(axis=0)
            grad_gap = g @ Wl.T           # (b, FILTERS)
            grad_relu = grad_gap[:, None, :] / d   # (b, 1, FILTERS)
            grad_relu = grad_relu * (conv_out > 0)  # ReLU grad
            grad_bc = grad_relu.sum(axis=(0, 1))
            grad_Wc = np.zeros_like(Wc)
            for k in range(KERNEL):
                grad_Wc[k] = (xb[:, k:k+d].T @ grad_relu[:, 0, :]).sum(axis=0) + L2 * Wc[k]
            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, KERNEL, FILTERS, C
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    # Normalization params
    norm = mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    # Conv weights (KERNEL, FILTERS) row-major, then bias
    conv_w = Wc.astype("<f4").tobytes()
    conv_b = bc.astype("<f4").tobytes()
    # Linear weights (FILTERS, C) row-major, then bias
    lin_w = Wl.astype("<f4").tobytes()
    lin_b = bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + norm + conv_w + conv_b + lin_w + lin_b)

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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K != 3 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 8L*d + 4L*(K*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + K*H;
    const float *Wl = bc + H;
    const float *bl = Wl + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(d * H * sizeof(float));
    float *gap = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize + pad with zeros (implicit by not reading out of bounds)
        float xn[66];
        xn[0] = 0.0f; xn[d+1] = 0.0f;
        for (int j = 0; j < d; j++) xn[j+1] = (xi[j] - mu[j]) / sd[j];

        // Conv1d with padding=1, kernel=3, stride=1 -> output length d
        for (int f = 0; f < H; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += xn[j+kk] * Wc[kk*H + f];
                }
                conv_out[j*H + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j*H + f];
            gap[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < H; f++) acc += gap[f] * Wl[f*C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```