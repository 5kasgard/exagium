```hypothesis
Family: label-tcn1 (tiny 1D temporal CNN). The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a 1D convolution with a few filters captures better than per-position linear features. A single conv layer (16 filters, kernel 5) + ReLU + global max pool + linear classifier adds only ~5k MACs/item but models local structure. If dev accuracy does not exceed label-linear by >0.5 pp, the temporal inductive bias is not helping.
```
```python
"""label-tcn1: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1, 16, k=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(16, 2).
Deterministic (seed 1), single-thread, Adam lr=3e-3, L2=1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights: magic 0x54434E31, d, H=16, C=2, k=5; float32 mean[d], std[d], W_conv[H][k], b_conv[H], W_lin[H][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

H, K = 16, 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (using training statistics)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # [n, d]

    # Conv1d: input [n, 1, d] -> output [n, H, d] (padding=2, kernel=5)
    # Weights: W_conv [H, 5], b_conv [H]
    W_conv = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / (K))).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    # Linear: W_lin [H, C], b_lin [C]
    W_lin = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # [B, d]
            yy = y[idx]          # [B]
            B = x.shape[0]

            # Forward: Conv1d with padding=2
            # x_pad [B, d+4]
            x_pad = np.pad(x, ((0, 0), (2, 2)), mode='constant')
            # conv_out [B, H, d]
            conv_out = np.zeros((B, H, d), np.float32)
            for h in range(H):
                for t in range(d):
                    conv_out[:, h, t] = (x_pad[:, t:t+K] @ W_conv[h]) + b_conv[h]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time -> [B, H]
            pool_out = relu_out.max(axis=2)
            # Linear
            logits = pool_out @ W_lin + b_lin  # [B, C]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # [B, C]

            # Backprop: Linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin  # [H, C]
            grad_b_lin = grad_logits.sum(axis=0)                # [C]
            grad_pool = grad_logits @ W_lin.T                   # [B, H]

            # Backprop: Global max pool (gradient routed to max positions)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for h in range(H):
                    t_max = np.argmax(relu_out[b, h])
                    grad_relu[b, h, t_max] = grad_pool[b, h]

            # Backprop: ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop: Conv1d
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for h in range(H):
                for t in range(d):
                    grad_W_conv[h] += (x_pad[:, t:t+K].T @ grad_conv[:, h, t])
                grad_b_conv[h] = grad_conv[:, h, :].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t = epoch * (n // BATCH) + (s // BATCH) + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C, K; then mean[d], std[d], W_conv[H][K], b_conv[H], W_lin[H][C], b_lin[C]
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, H, C, K)
    weight_bytes = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weight_bytes)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1).
 * Weights: magic 0x54434E31, d, H, C, K; float32 mean[d], std[d], W_conv[H][K], b_conv[H], W_lin[H][C], b_lin[C].
 * Forward: z-score -> Conv1d(H, K=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear -> argmax. */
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
    if (d <= 0 || H <= 0 || C <= 0 || C > 256 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W_conv = p; p += (long)H * K;
    const float *b_conv = p; p += H;
    const float *W_lin  = p; p += (long)H * C;
    const float *b_lin  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * H * d);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=2, kernel=5
        // Input xn[d], padded to d+4 with zeros at edges
        for (int h = 0; h < H; h++) {
            const float *W = W_conv + h * K;
            float b = b_conv[h];
            for (int t = 0; t < d; t++) {
                float acc = b;
                // kernel indices: t-2, t-1, t, t+1, t+2
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < d) {
                        acc += xn[idx] * W[kk];
                    }
                }
                conv_out[h * d + t] = acc;
            }
        }

        // ReLU + Global Max Pool
        for (int h = 0; h < H; h++) {
            float maxv = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[h * d + t];
                if (v > maxv) maxv = v;
            }
            pool_out[h] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int h = 0; h < H; h++) {
                acc += pool_out[h] * W_lin[h * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```