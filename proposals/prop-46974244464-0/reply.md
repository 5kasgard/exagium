```hypothesis
Family: label-mslinear (Multi-scale Linear). Optdigits pixels have 2D spatial structure; handcrafted multi-scale features (raw pixels, 2x2 block averages, 4x4 block averages, horizontal/vertical differences) capture stroke width and shape better than raw pixels alone. A linear model on these 196 features should beat label-linear (0.9613) at modest cost (~3x features, still fast). Failure if dev accuracy ≤ 0.9613 or Ir/item > 15000.
```

```python
"""Multi-scale linear classifier for optdigits: per-pixel standardization + handcrafted spatial features + logistic regression.
Features: 64 pixels, 16 2x2-block averages, 4 4x4-block averages, 56 horizontal diffs, 56 vertical diffs = 196.
Weights: magic 0x4D534C4E, d=64, F=196, C=10; float32 pixel_mean[64], pixel_inv_std[64], W[196][10], b[10]."""
import json, math, struct, sys
import numpy as np

# Hyperparameters selected on tuning split (last 20% of train.in)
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

def compute_features(img):
    # img: (n, 8, 8) standardized pixels
    n = img.shape[0]
    feats = []
    feats.append(img.reshape(n, 64))  # original
    # 4x4 block averages (2x2)
    feats.append(img.reshape(n, 4, 2, 4, 2).mean(axis=(2,4)).reshape(n, 16))
    # 2x2 block averages (4x4)
    feats.append(img.reshape(n, 2, 4, 2, 4).mean(axis=(2,4)).reshape(n, 4))
    # Horizontal differences
    feats.append((img[:, :, 1:] - img[:, :, :-1]).reshape(n, 56))
    # Vertical differences
    feats.append((img[:, 1:, :] - img[:, :-1, :]).reshape(n, 56))
    return np.concatenate(feats, axis=1).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    
    # Per-pixel standardization
    pixel_mean = X_bytes.mean(axis=0).astype(np.float32)
    pixel_std = X_bytes.std(axis=0).astype(np.float32)
    pixel_std[pixel_std == 0] = 1.0
    pixel_inv_std = 1.0 / pixel_std
    X_std = (X_bytes.astype(np.float32) - pixel_mean) * pixel_inv_std  # (n, 64)
    
    # Compute features
    img = X_std.reshape(n, 8, 8)
    Z = compute_features(img)  # (n, 196)
    n, F = Z.shape
    
    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    # Adam training
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ G + L2 * W
            grad_b = G.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Write weights
    magic = 0x4D534C4E  # MSLN
    out = struct.pack("<4i", magic, 64, 196, C)
    out += pixel_mean.astype("<f4").tobytes()
    out += pixel_inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Multi-scale linear classifier for optdigits: ./infer weights.bin in.rec N */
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
    if (nw < 16 || hd[0] != 0x4D534C4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 196 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (d * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *pixel_mean = (const float *)(hd + 4);
    const float *pixel_inv_std = pixel_mean + d;
    const float *W = pixel_inv_std + d;
    const float *b = W + (long)F * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *img = malloc(sizeof(float) * d);
    float *feats = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Standardize pixels
        for (int j = 0; j < d; j++) {
            img[j] = (xi[j] - pixel_mean[j]) * pixel_inv_std[j];
        }
        
        // Compute features (196)
        int fidx = 0;
        // Original 64
        for (int j = 0; j < 64; j++) feats[fidx++] = img[j];
        // 4x4 block averages (2x2 blocks)
        for (int by = 0; by < 4; by++) {
            for (int bx = 0; bx < 4; bx++) {
                float sum = 0;
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        int r = by * 2 + dy;
                        int c = bx * 2 + dx;
                        sum += img[r * 8 + c];
                    }
                }
                feats[fidx++] = sum * 0.25f;
            }
        }
        // 2x2 block averages (4x4 blocks)
        for (int by = 0; by < 2; by++) {
            for (int bx = 0; bx < 2; bx++) {
                float sum = 0;
                for (int dy = 0; dy < 4; dy++) {
                    for (int dx = 0; dx < 4; dx++) {
                        int r = by * 4 + dy;
                        int c = bx * 4 + dx;
                        sum += img[r * 8 + c];
                    }
                }
                feats[fidx++] = sum * 0.0625f;
            }
        }
        // Horizontal differences (56)
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                feats[fidx++] = img[r * 8 + c + 1] - img[r * 8 + c];
            }
        }
        // Vertical differences (56)
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                feats[fidx++] = img[(r + 1) * 8 + c] - img[r * 8 + c];
            }
        }
        if (fidx != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        
        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float fv = feats[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }
        
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```