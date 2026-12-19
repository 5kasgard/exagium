```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear head).
Why: Anomalies are local temporal patterns (spike, step, frequency change) that a linear per-position model cannot capture. A tiny 1D CNN with kernel 3, 16 filters, ReLU, and global average pooling learns shift-invariant detectors for these patterns while staying extremely small (≈ 1 kB weights, ≈ 3k FLOPs/item).
Failure signal: If dev accuracy ≤ label-linear (≈ 0.90) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture per card: per-position z-score → Conv1d(K=16, kernel=3, pad=1) → ReLU
→ GlobalAvgPool → Linear(2). Weights: magic 0x434E4E31, d, K, C; float32
mean[d], inv_std[d], W_conv[K][3], b_conv[K], W_fc[C][K], b_fc[C].
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch 64, epochs ≤100."""
import json, math, struct, sys
import numpy as np

K = 16            # number of filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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

    # per-position z-score statistics
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd

    # normalized data float32 [n, d]
    Xn = ((X.astype(np.float32) - mu) * inv_sd)

    # weights
    W_conv = (rng.normal(0, math.sqrt(2.0 / 3), (K, 3)).astype(np.float32)  # He init
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # training loop
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # [B, d]
            yy = y[idx]

            # forward
            # conv1d with padding=1: output [B, d, K]
            # simple loop over filters and positions (d=64 small)
            B = x.shape[0]
            conv_out = np.zeros((B, d, K), np.float32)
            for f in range(K):
                w = W_conv[f]
                for i in range(d):
                    # indices i-1, i, i+1 with zero padding
                    vals = np.zeros(3, np.float32)
                    if i - 1 >= 0:
                        vals[0] = x[:, i - 1]
                    vals[1] = x[:, i]
                    if i + 1 < d:
                        vals[2] = x[:, i + 1]
                    conv_out[:, i, f] = (vals * w).sum(axis=1) + b_conv[f]
            h = np.maximum(conv_out, 0)          # ReLU
            pooled = h.mean(axis=1)              # [B, K]
            logits = pooled @ W_fc.T + b_fc      # [B, C]

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # backward
            grad_W_fc = probs.T @ pooled + L2 * W_fc
            grad_b_fc = probs.sum(axis=0)
            grad_pooled = probs @ W_fc
            grad_h = grad_pooled[:, None, :] / d
            grad_h = grad_h * (conv_out > 0)     # ReLU grad

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(K):
                for i in range(d):
                    g = grad_h[:, i, f]
                    if i - 1 >= 0:
                        grad_W_conv[f, 0] += (g * x[:, i - 1]).sum()
                    grad_W_conv[f, 1] += (g * x[:, i]).sum()
                    if i + 1 < d:
                        grad_W_conv[f, 2] += (g * x[:, i + 1]).sum()
                    grad_b_conv[f] += g.sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, K, C
 *   float32 mean[d], inv_std[d], W_conv[K][3], b_conv[K], W_fc[C][K], b_fc[C] */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * d + 3L * K + K + (long)C * K + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + 3L * K;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) * inv_std[j];

        // conv1d K filters, kernel 3, pad 1
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * 3;
            float b = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                if (j - 1 >= 0) acc += xn[j - 1] * w[0];
                acc += xn[j] * w[1];
                if (j + 1 < d) acc += xn[j + 1] * w[2];
                conv_out[j * K + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * K + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            const float *w = W_fc + c * K;
            for (int f = 0; f < K; f++) acc += pooled[f] * w[f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```