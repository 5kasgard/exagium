```hypothesis
Family: label-tcn1 (1-layer Temporal Convolutional Network). Anomalies are local temporal patterns (spikes, edges, frequency shifts) in smooth sinusoids; 1D convolutions with small kernels detect these efficiently. A 16-filter, kernel-3 conv + global max pooling + linear head has ~1k params, trains fast, and should surpass linear accuracy. If dev accuracy ≤ label-linear, local temporal structure is not the key discriminant.
```
```python
"""label-tcn1: 1D temporal CNN for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->16, k=3, padding=same) -> ReLU -> GlobalMaxPool -> Linear(16->2).
Exports: magic 0x54434E31, d=64, H=16, C=2, K=3; float32 mean[64], std[64], W_conv[3*16], b_conv[16], W_fc[16*2], b_fc[2]."""
import json, math, struct, sys

import numpy as np

H, K, SEED = 16, 3, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring (match label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, 64)

    # Initialize conv weights: (K, 1, H) -> (K, H)
    W_conv = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    # Initialize FC weights: (H, C)
    W_fc = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d_same(x, W, b):  # x: (B, 64), W: (3, H), b: (H,) -> (B, 64, H)
        B = x.shape[0]
        # pad x with zeros on both sides: (B, 66)
        xp = np.pad(x, ((0, 0), (1, 1)), mode='constant')
        out = np.zeros((B, d, H), np.float32)
        for i in range(d):
            # xp[:, i:i+K] @ W + b
            out[:, i, :] = xp[:, i:i+K] @ W + b
        return out

    def forward(x):
        h = conv1d_same(x, W_conv, b_conv)  # (B, 64, H)
        h = np.maximum(h, 0)                # ReLU
        h = h.max(axis=1)                   # GlobalMaxPool -> (B, H)
        logits = h @ W_fc + b_fc            # (B, C)
        return logits, h

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)           # (B, C)
            # FC gradients
            grad_W_fc = h.T @ g + L2 * W_fc        # (H, C)
            grad_b_fc = g.sum(axis=0)              # (C,)
            # Backprop to h
            gh = g @ W_fc.T                        # (B, H)
            # ReLU mask
            gh *= (h > 0).astype(np.float32)       # Wait: h is after maxpool, need mask from conv output
            # Need to recompute conv output for mask or store it. Let's store conv_out in forward.
            # Redesign forward to return conv_out for backprop.
            pass

    # The above backprop is incomplete; need proper gradient through maxpool and conv.
    # Let's implement a simpler but correct backprop by storing intermediates.

    # Re-initialize for clean training loop
    W_conv = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_fc = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            B = len(idx)

            # Forward with intermediates
            xp = np.pad(xb, ((0, 0), (1, 1)), mode='constant')  # (B, 66)
            conv_out = np.zeros((B, d, H), np.float32)
            for i in range(d):
                conv_out[:, i, :] = xp[:, i:i+K] @ W_conv + b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                    # (B, H)
            # For maxpool gradient, need argmax indices
            pool_argmax = relu_out.argmax(axis=1)              # (B, H)
            logits = pool_out @ W_fc + b_fc                    # (B, C)

            # Loss gradient
            P = np.exp(logits - logits.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(B), yb] -= 1.0
            g = (P / B).astype(np.float32)                     # (B, C)

            # FC gradients
            grad_W_fc = pool_out.T @ g + L2 * W_fc
            grad_b_fc = g.sum(axis=0)

            # Backprop to pool_out
            g_pool = g @ W_fc.T                                # (B, H)

            # Backprop through maxpool: scatter to relu_out gradient
            g_relu = np.zeros_like(relu_out)
            for b in range(B):
                for h_idx in range(H):
                    g_relu[b, pool_argmax[b, h_idx], h_idx] = g_pool[b, h_idx]

            # Backprop through ReLU
            g_relu *= (conv_out > 0).astype(np.float32)

            # Backprop through conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for i in range(d):
                # xp[:, i:i+K].T @ g_relu[:, i, :] -> (K, H)
                grad_W_conv += xp[:, i:i+K].T @ g_relu[:, i, :]
            grad_b_conv = g_relu.sum(axis=(0, 1))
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

    # Export weights
    # magic, d, H, C, K
    out = struct.pack("<5i", 0x54434E31, d, H, C, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
 * 1D Conv (k=3, 16 filters) + ReLU + GlobalMaxPool + Linear(16->2).
 * Weights format: magic 0x54434E31, int32 d,H,C,K; float32 mean[d], std[d], W_conv[K*H], b_conv[H], W_fc[H*C], b_fc[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 16 || C != 2 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)K * H;
    const float *b_conv = ptr; ptr += H;
    const float *W_fc = ptr; ptr += (long)H * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * H);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad implicitly by handling boundaries
        // Conv1d same padding with K=3: for each output position j in 0..63,
        // input indices j-1, j, j+1 (with zero padding at boundaries)
        for (int j = 0; j < d; j++) {
            for (int h = 0; h < H; h++) {
                float acc = b_conv[h];
                // k=0 -> input j-1
                if (j - 1 >= 0) {
                    float xn = (xi[j - 1] - mean[j - 1]) / std[j - 1];
                    acc += xn * W_conv[0 * H + h];
                }
                // k=1 -> input j
                {
                    float xn = (xi[j] - mean[j]) / std[j];
                    acc += xn * W_conv[1 * H + h];
                }
                // k=2 -> input j+1
                if (j + 1 < d) {
                    float xn = (xi[j + 1] - mean[j + 1]) / std[j + 1];
                    acc += xn * W_conv[2 * H + h];
                }
                conv_out[j * H + h] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // GlobalMaxPool over time (d positions)
        for (int h = 0; h < H; h++) {
            float mx = conv_out[h]; // j=0
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * H + h];
                if (v > mx) mx = v;
            }
            pool_out[h] = mx;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int h = 0; h < H; h++) {
                acc += pool_out[h] * W_fc[(long)h * C + c];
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