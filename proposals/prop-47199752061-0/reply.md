```hypothesis
Family: label-cnn (tiny 2D CNN with weight-sharing). The 8x8 optdigits images have strong local spatial structure that a linear per-pixel model ignores. One 3x3 conv layer (8 filters, ReLU, global average pooling) + linear head has ~200 learnable params and exploits translation invariance. Exported as per-filter/offset lookup tables (8*9*256 floats) for fast integer-only inference. Expected to beat label-linear (0.961) on accuracy; if dev accuracy <= 0.965 or inference cost > 2x label-linear, the hypothesis fails.
```
```python
"""label-cnn: tiny 2D CNN for 8x8 ordinal images (optdigits).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 8x8x1 -> 3x3 conv, 8 filters, pad=1 -> ReLU -> global avg pool -> linear 8->10.
Exported as lookup tables: int32 magic 0x434E4E31, d, H, C, K; float32 T[H][K*K][256], b1[H], W2[H][C], b2[C].
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 64, 600000, 100
H, K = 8, 3  # num_filters, kernel_size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k=3):
    """x: (n, 8, 8) -> patches: (n, 64, k*k) with zero padding."""
    n = x.shape[0]
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), mode='constant')
    patches = np.zeros((n, 64, k * k), dtype=np.float32)
    for i in range(8):
        for j in range(8):
            idx = i * 8 + j
            patches[:, idx, :] = xp[:, i:i + k, j:j + k].reshape(n, -1)
    return patches


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Normalize 0..16 to 0..1
    Xf = (X.astype(np.float32) / 16.0).reshape(n, 8, 8)
    patches = im2col(Xf, K)  # (n, 64, 9)

    rng = np.random.default_rng(SEED)
    # Conv weights: (H, 9), bias: (H,)
    W1 = (rng.uniform(-1, 1, (H, K * K)) * math.sqrt(6.0 / (K * K))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Linear: (H, C), bias: (C,)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            pt = patches[idx]          # (b, 64, 9)
            yy = y[idx]                # (b,)
            b = pt.shape[0]

            # Forward
            conv = pt @ W1.T + b1      # (b, 64, H)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)   # (b, H)
            logits = pool @ W2 + b2    # (b, C)

            # Backward
            g_logits = softmax_grad(logits, yy)          # (b, C)
            g_W2 = pool.T @ g_logits + L2 * W2           # (H, C)
            g_b2 = g_logits.sum(axis=0)                  # (C,)
            g_pool = g_logits @ W2.T                     # (b, H)
            g_relu = g_pool[:, None, :] / 64.0           # (b, 1, H) broadcast to (b, 64, H)
            g_relu[conv <= 0] = 0
            g_W1 = g_relu.transpose(0, 2, 1) @ pt + L2 * W1  # (b, H, 64) @ (b, 64, 9) -> sum over b -> (H, 9)
            g_W1 = g_W1.sum(axis=0)
            g_b1 = g_relu.sum(axis=(0, 1))               # (H,)

            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T[H][9][256] = W1[h, o] * (v/16.0)
    T = np.zeros((H, K * K, 256), dtype=np.float32)
    v_scaled = np.arange(256, dtype=np.float32) / 16.0
    for h in range(H):
        for o in range(K * K):
            T[h, o, :] = W1[h, o] * v_scaled

    # Pack weights
    # header: magic, d, H, C, K
    out = struct.pack("<5i", 0x434E4E31, 64, H, C, K)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 row-major, values 0..16). Output: 1 byte class 0..9.
 * Weights format: magic 0x434E4E31, d=64, H=8, C=10, K=3;
 * float32 T[H][K*K][256], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || K != 3 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)H * K * K * 256 + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)H * K * K * 256;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);

    const int offs[9][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,0},{0,1},{1,-1},{1,0},{1,1}};

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // conv + ReLU + global avg pool
        for (int h = 0; h < H; h++) pool[h] = 0.0f;
        for (int iy = 0; iy < 8; iy++) {
            for (int ix = 0; ix < 8; ix++) {
                for (int h = 0; h < H; h++) {
                    float acc = b1[h];
                    for (int o = 0; o < 9; o++) {
                        int yy = iy + offs[o][0];
                        int xx = ix + offs[o][1];
                        unsigned char v = (yy >= 0 && yy < 8 && xx >= 0 && xx < 8) ? xi[yy * 8 + xx] : 0;
                        acc += T[((long)h * 9 + o) * 256 + v];
                    }
                    if (acc > 0.0f) pool[h] += acc;
                }
            }
        }
        for (int h = 0; h < H; h++) pool[h] /= 64.0f;

        // linear
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ph = pool[h];
            if (ph == 0.0f) continue;
            for (int c = 0; c < C; c++) scores[c] += ph * W2[(long)h * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```