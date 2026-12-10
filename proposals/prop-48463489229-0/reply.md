```hypothesis
Family: label-cnn1 (tiny 1-layer CNN with global average pooling).
Why: Optdigits are 8x8 images; a small CNN exploits spatial locality better than linear models. With 8 filters (3x3), ReLU, GAP, and a linear head (~200 params), it should exceed label-linear's 0.9613 accuracy at similar inference cost (~6k Ir/item).
Failure signal: Dev accuracy ≤ 0.9613 or Ir/item > 10000.
```
```python
"""label-cnn1: Tiny CNN for 8x8 digit images. Conv(1->8, 3x3, pad=1), ReLU, GlobalAvgPool, Linear(8->10).
Per-pixel z-score normalization. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic seed=1. Exports: magic, d, H, C; mean[d], std[d]; conv_w[H][3][3], conv_b[H]; fc_w[H][C], fc_b[C]."""
import json, math, struct, sys
import numpy as np

H = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k=3, pad=1):
    """x: (N, 1, 8, 8) -> (N, 8, 8, k*k)"""
    N = x.shape[0]
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    cols = np.zeros((N, 8, 8, k*k), dtype=np.float32)
    for i in range(8):
        for j in range(8):
            patch = x_pad[:, :, i:i+k, j:j+k]
            cols[:, i, j, :] = patch.reshape(N, k*k)
    return cols  # (N, 8, 8, 9)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel z-score
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd).reshape(-1, 1, 8, 8)  # (N,1,8,8)

    # Initialize weights
    conv_w = (rng.uniform(-1, 1, (H, 1, K, K)) * math.sqrt(6.0 / (K*K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]           # (B,1,8,8)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            col = im2col(x, K, 1)                    # (B,8,8,9)
            col = col.reshape(B, 64, 9)              # (B,64,9)
            conv_w_flat = conv_w.reshape(H, 9)       # (H,9)
            h = col @ conv_w_flat.T + conv_b         # (B,64,H)
            h = np.maximum(h, 0)                     # ReLU
            gap = h.mean(axis=1)                     # (B,H)
            logits = gap @ fc_w + fc_b               # (B,C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B                               # (B,C)

            # Backprop
            # fc_w: (H,C), fc_b: (C)
            grad_fc_w = gap.T @ probs + L2 * fc_w    # (H,C)
            grad_fc_b = probs.sum(axis=0)            # (C)

            # gap gradient: (B,H)
            grad_gap = probs @ fc_w.T                # (B,H)

            # ReLU gradient
            grad_h = grad_gap[:, None, :]            # (B,1,H) broadcast to (B,64,H)
            grad_h = grad_h * (h > 0)                # (B,64,H)

            # conv_w gradient: col (B,64,9) ^ grad_h (B,64,H) -> (H,9)
            grad_conv_w_flat = np.zeros((H, 9), np.float32)
            for u in range(H):
                grad_conv_w_flat[u] = col[:, :, :].transpose(1,0,2).reshape(64, -1) @ grad_h[:, :, u]  # Wrong indexing

            # Let's do it properly with einsum or loops
            # col: (B, 64, 9), grad_h: (B, 64, H)
            # grad_conv_w_flat[u, k] = sum_b sum_pos col[b, pos, k] * grad_h[b, pos, u]
            grad_conv_w_flat = np.einsum('bpk,bpu->uk', col, grad_h) + L2 * conv_w_flat
            grad_conv_b = grad_h.sum(axis=(0,1))     # (H)

            grads = [grad_conv_w_flat.reshape(H,1,K,K), grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                t += 1
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Header: magic, d, H, C
    # Then: mean[d], std[d] (float32)
    #       conv_w[H][K][K], conv_b[H]
    #       fc_w[H][C], fc_b[C]
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * Architecture: 8x8 input, per-pixel z-score, Conv2d(1->8, 3x3, pad=1), ReLU, GlobalAvgPool, Linear(8->10).
 * Weights format: magic(0x434E4E31), d, H, C; float32 mean[d], std[d]; conv_w[H][3][3], conv_b[H]; fc_w[H][C], fc_b[C].
 * Input record: d bytes (64). Output record: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], H = (int)hd[2], C = (int)hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += H * 3 * 3;
    const float *conv_b = ptr; ptr += H;
    const float *fc_w = ptr; ptr += H * C;
    const float *fc_b = ptr; ptr += C;

    size_t expected = 16 + 4L * (2L*d + H*3*3 + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float img[64], col[64][9], h_map[64][8], gap[8], logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and prepare image
        for (int j = 0; j < d; j++) {
            img[j] = (xi[j] - mean[j]) / std[j];
        }

        // im2col with padding=1: for each output position (y,x) in 8x8, extract 3x3 patch
        for (int py = 0; py < 8; py++) {
            for (int px = 0; px < 8; px++) {
                int idx = 0;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = py + ky - 1;
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = px + kx - 1;
                        float val = 0.0f;
                        if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                            val = img[iy * 8 + ix];
                        }
                        col[py * 8 + px][idx++] = val;
                    }
                }
            }
        }

        // Conv + ReLU: for each filter u, each position p: sum_k col[p][k] * conv_w[u][k] + conv_b[u]
        for (int u = 0; u < H; u++) {
            const float *w = conv_w + u * 9;
            for (int p = 0; p < 64; p++) {
                float acc = conv_b[u];
                for (int k = 0; k < 9; k++) acc += col[p][k] * w[k];
                h_map[p][u] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pool over 64 positions
        for (int u = 0; u < H; u++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += h_map[p][u];
            gap[u] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int u = 0; u < H; u++) acc += gap[u] * fc_w[u * C + c];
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