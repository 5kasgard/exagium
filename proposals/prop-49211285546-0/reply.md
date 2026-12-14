```hypothesis
Family: label-localpoly — linear classifier on z-scored pixels plus products of spatially adjacent pixel pairs (horizontal and vertical neighbors). The 8×8 digit images have strong local stroke structure; pairwise products of neighbors capture curvature and continuity that a purely linear model misses, while adding only 112 features (vs. 2080 for full quadratic) keeping inference fast. If dev accuracy ≤ 0.965 (barely above label-linear's 0.9613), the local interactions are insufficient and the family fails.
```
```python
import json, math, struct, sys

import numpy as np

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    n = X_bytes.shape[0]

    # Z-score per pixel (ordinal encoding)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std  # (n, 64)

    # Spatial polynomial features: 64 linear + 56 horizontal + 56 vertical = 176
    n_features = 64 + 56 + 56
    F = np.zeros((n, n_features), dtype=np.float32)
    F[:, :64] = Z
    idx = 64
    # Horizontal neighbors (r, c) * (r, c+1)
    for r in range(8):
        for c in range(7):
            i1 = r * 8 + c
            i2 = r * 8 + c + 1
            F[:, idx] = Z[:, i1] * Z[:, i2]
            idx += 1
    # Vertical neighbors (r, c) * (r+1, c)
    for r in range(7):
        for c in range(8):
            i1 = r * 8 + c
            i2 = (r + 1) * 8 + c
            F[:, idx] = Z[:, i1] * Z[:, i2]
            idx += 1
    assert idx == n_features

    # Train linear classifier with Adam (same hyperparams as label-linear)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_features, C)) * math.sqrt(6.0 / n_features)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            f_batch = F[idx_batch]
            y_batch = y[idx_batch]
            logits = f_batch @ W + b
            g = softmax_grad(logits, y_batch)
            grad_W = f_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights: magic, d, n_features, C, mean[64], std[64], W[176*10], b[10]
    magic = 0x4C4F4350  # 'LOC P'
    out = struct.pack("<4i", magic, d, n_features, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C4F4350) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_features = hd[2], C = hd[3];
    if (d != 64 || n_features != 176 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + (long)n_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)n_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *f = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        // Features: 64 linear
        memcpy(f, z, sizeof(float) * 64);
        int idx = 64;
        // Horizontal products
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int i1 = r * 8 + c;
                int i2 = r * 8 + c + 1;
                f[idx++] = z[i1] * z[i2];
            }
        }
        // Vertical products
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int i1 = r * 8 + c;
                int i2 = (r + 1) * 8 + c;
                f[idx++] = z[i1] * z[i2];
            }
        }
        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int feat = 0; feat < n_features; feat++) {
            float fv = f[feat];
            if (fv != 0.0f) {
                const float *w = W + (long)feat * C;
                for (int c = 0; c < C; c++) scores[c] += fv * w[c];
            }
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```