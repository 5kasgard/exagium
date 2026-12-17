```hypothesis
Family: label-tcn1 (tiny 1D CNN). 16 filters, kernel 5, global average pooling, linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns invisible to per-byte
linear models. A width-5 1D conv captures these with ~200 params and ~5k FLOPs/item.
Failure: If dev accuracy <= label-linear, the temporal structure is not exploitable by this capacity.
```

```python
"""label-tcn1: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64) -> Conv1D(16 filters, kernel=5, padding=2) -> ReLU -> GlobalAvgPool -> Linear(2)
Deterministic: seed=1, Adam, single thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
SAMPLES = 600000
N_FILTERS = 16
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2 to keep length 64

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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64 and C == 2

    # Normalize input to [-1, 1] float32
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (n_filters, kernel)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # FC weights: (n_filters, C)
    W_fc = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # Conv1D with padding=2, stride=1 -> (B, 64, n_filters)
        # Use im2col for simplicity (small sizes)
        out = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                idx = k  # padding=2 means kernel centered, so input index = t + k - 2
                # Actually with padding=2, output[t] = sum_k W[k] * input[t + k - 2]
                # For t=0, k=0 -> input[-2] = 0 (padding)
                # We'll just loop
                pass
        # Simpler: direct convolution loops (fast enough for B=64, d=64, F=16, K=5)
        conv_out = np.zeros((B, d, N_FILTERS), np.float32)
        for b in range(B):
            for t in range(d):
                for f in range(N_FILTERS):
                    acc = b_conv[f]
                    for k in range(KERNEL):
                        idx = t + k - PADDING
                        if 0 <= idx < d:
                            acc += x[b, idx] * W_conv[f, k]
                    conv_out[b, t, f] = acc
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global average pooling over time
        pooled = conv_out.mean(axis=1)  # (B, n_filters)
        # FC
        logits = pooled @ W_fc + b_fc  # (B, C)
        return logits, pooled, conv_out

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B  # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward
            logits, pooled, conv_out = forward(xb)

            # Backward
            grad_logits = softmax_grad(logits, yb)  # (B, C)

            # FC gradients
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc  # (F, C)
            grad_b_fc = grad_logits.sum(axis=0)             # (C,)

            # Pooling gradients: (B, F)
            grad_pooled = grad_logits @ W_fc.T              # (B, F)

            # Conv_out gradients: (B, d, F) - broadcasting pool grad over time
            grad_conv_out = grad_pooled[:, None, :] / d     # (B, d, F)

            # ReLU mask
            grad_conv_out[conv_out <= 0] = 0

            # Conv weight gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for b in range(B):
                for ti in range(d):
                    for f in range(N_FILTERS):
                        g = grad_conv_out[b, ti, f]
                        grad_b_conv[f] += g
                        for k in range(KERNEL):
                            idx_in = ti + k - PADDING
                            if 0 <= idx_in < d:
                                grad_W_conv[f, k] += g * xb[b, idx_in]
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, n_filters, kernel, C
    # Then: W_conv (F*K), b_conv (F), W_fc (F*C), b_fc (C) all float32 little-endian
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Tiny 1D CNN: 16 filters, kernel 5, padding 2, ReLU, global avg pool, linear(2).
 * Input: 64 bytes per record. Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = (K - 1) / 2;  // 2
    size_t expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float conv_out[64][16];   // [time][filter]
    float pooled[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1] and compute conv
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) {
                        float xval = (xi[idx] - 127.5f) / 127.5f;
                        acc += xval * W_conv[f * K + kk];
                    }
                }
                conv_out[t][f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pooled[f] = sum / d;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```