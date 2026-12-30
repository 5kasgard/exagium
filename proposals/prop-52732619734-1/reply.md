```hypothesis
A tiny 1D CNN (4 filters, kernel=3, global max-pool, linear head) exploits local temporal structure of sinusoids: spikes create large filter responses, level shifts create sustained offsets, frequency changes alter zero-crossing patterns. With only ~100 parameters it should exceed label-linear accuracy (target >0.98) at far lower CPU cost (<10k instructions/item). Failure: accuracy <0.97 or cost >50k instructions.
```
```python
import json, math, struct, sys

import numpy as np

# Tiny CNN: Conv1d(1->4, k=3), ReLU, GlobalMaxPool, Linear(4->2)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
C_OUT, K = 4, 3  # output channels, kernel size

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
    d = X.shape[1]  # 64
    rng = np.random.default_rng(SEED)

    # Byte to float: map 0..255 to approx [-4, 4] (inverse of (x+4)/8*255)
    lut = ((np.arange(256, dtype=np.float32) / 255.0) * 8.0 - 4.0).astype(np.float32)
    Xf = lut[X]  # (n, d)

    # Initialize weights
    # Conv: weight[C_OUT, K], bias[C_OUT]
    W_conv = (rng.uniform(-1, 1, (C_OUT, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    # FC: weight[C_OUT, C], bias[C]
    W_fc = (rng.uniform(-1, 1, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward: Conv1d (valid, no padding) -> (B, d-K+1, C_OUT)
            conv_out = np.zeros((B, d - K + 1, C_OUT), np.float32)
            for c in range(C_OUT):
                for k in range(K):
                    conv_out[:, :, c] += x[:, k:k + d - K + 1] * W_conv[c, k]
                conv_out[:, :, c] += b_conv[c]
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global max pool over time -> (B, C_OUT)
            pooled = h.max(axis=1)
            # Linear
            logits = pooled @ W_fc + b_fc  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Backprop
            # FC
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T  # (B, C_OUT)

            # Max pool: gradient routes to max position
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)  # (B, C_OUT)
            for c in range(C_OUT):
                grad_h[np.arange(B), max_pos[:, c], c] = grad_pooled[:, c]

            # ReLU mask
            grad_conv = grad_h * (conv_out > 0)

            # Conv weights
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for c in range(C_OUT):
                for k in range(K):
                    grad_W_conv[c, k] = (x[:, k:k + d - K + 1] * grad_conv[:, :, c]).sum() + L2 * W_conv[c, k]
                grad_b_conv[c] = grad_conv[:, :, c].sum()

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

    # Export weights: magic, d, C_OUT, K, C; then W_conv, b_conv, W_fc, b_fc (all float32 LE)
    magic = 0x54434E31  # "T C N 1"
    out = struct.pack("<5i", magic, d, C_OUT, K, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_OUT = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || C_OUT < 1 || K < 1 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)C_OUT * K + C_OUT + (long)C_OUT * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)C_OUT * K;
    const float *W_fc = b_conv + C_OUT;
    const float *b_fc = W_fc + (long)C_OUT * C;

    // Byte to float lookup: (b/255)*8 - 4
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (i / 255.0f) * 8.0f - 4.0f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * C_OUT);
    float *pooled = malloc(sizeof(float) * C_OUT);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Conv1d + ReLU, track max per channel
        for (int c = 0; c < C_OUT; c++) pooled[c] = -1e30f;
        for (int t = 0; t <= d - K; t++) {
            for (int c = 0; c < C_OUT; c++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < K; kk++) {
                    sum += lut[xi[t + kk]] * W_conv[c * K + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > pooled[c]) pooled[c] = sum;
            }
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int u = 0; u < C_OUT; u++) sum += pooled[u] * W_fc[u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```