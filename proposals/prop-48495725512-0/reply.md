```hypothesis
Family: label-tinycnn (tiny 2D CNN: 3×3 conv, 8 filters, ReLU, global avg pool, linear).
Why: 8×8 digits have strong spatial locality; a tiny CNN exploits translation invariance with far fewer parameters than an MLP, beating linear accuracy (0.961) at competitive inference cost (~3k FMAs vs linear's 640 adds).
Failure signal: dev accuracy ≤ 0.961 or Ir/item ≥ 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.array([list(r) for r in X_bytes], dtype=np.float32) / 16.0
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    N, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 10

    X_img = X.reshape(N, 8, 8, 1)

    rng = np.random.default_rng(SEED)
    conv_W = rng.normal(0, math.sqrt(2.0 / 9), size=(H, 3, 3, 1)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    patch_indices = []
    for i in range(6):
        for j in range(6):
            idx = []
            for di in range(3):
                for dj in range(3):
                    idx.append((i + di) * 8 + (j + dj))
            patch_indices.append(idx)
    patch_indices = np.array(patch_indices, dtype=np.int32)

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_img[idx]
            yy = y[idx]
            B = len(idx)

            patches = x.reshape(B, 64)[:, patch_indices]
            patches_flat = patches.reshape(-1, 9)

            conv_W_flat = conv_W.reshape(9, H)
            conv_out_flat = patches_flat @ conv_W_flat + conv_b
            conv_out = conv_out_flat.reshape(B, 36, H)
            relu_out = np.maximum(conv_out, 0)

            pooled = relu_out.mean(axis=1)

            logits = pooled @ fc_W + fc_b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            d_fc_W = pooled.T @ probs + L2 * fc_W
            d_fc_b = probs.sum(axis=0)

            d_pooled = probs @ fc_W.T
            d_relu = d_pooled[:, None, :] / 36.0
            d_relu = np.broadcast_to(d_relu, (B, 36, H))
            d_relu[conv_out <= 0] = 0.0

            d_relu_flat = d_relu.reshape(-1, H)
            d_conv_W_flat = patches_flat.T @ d_relu_flat + L2 * conv_W_flat
            d_conv_b = d_relu_flat.sum(axis=0)

            grads = [d_conv_W_flat.reshape(H, 3, 3, 1), d_conv_b, d_fc_W, d_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x434E4E31, d, H, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (H * 9 + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *weights = (float *)(hd + 4);
    float *conv_W = weights;
    float *conv_b = conv_W + H * 9;
    float *fc_W = conv_b + H;
    float *fc_b = fc_W + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float conv_out[36][8];
    float pooled[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float input[64];
        for (int p = 0; p < 64; p++) input[p] = xi[p] / 16.0f;

        for (int fi = 0; fi < 36; fi++) {
            int row = fi / 6;
            int col = fi % 6;
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                for (int di = 0; di < 3; di++) {
                    for (int dj = 0; dj < 3; dj++) {
                        int idx = (row + di) * 8 + (col + dj);
                        int w_idx = h * 9 + di * 3 + dj;
                        sum += input[idx] * conv_W[w_idx];
                    }
                }
                conv_out[fi][h] = sum > 0 ? sum : 0;
            }
        }

        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int fi = 0; fi < 36; fi++) sum += conv_out[fi][h];
            pooled[h] = sum / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * fc_W[h * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```