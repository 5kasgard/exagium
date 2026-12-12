```hypothesis
Family: label-tinycnn (tiny CNN for 8x8 digits). Digits have strong local spatial correlations (strokes, loops) that linear models on flattened pixels miss. A 3×3 conv with 8 filters + global avg pooling + linear layer has only ~170 parameters, trains fast, and inference is ~3K MACs/item. Should beat label-linear (0.961) approaching label-mlp16 (0.977) at lower cost. Failure: if dev accuracy ≤ 0.961 or inference cost > label-linear.
```
```python
"""label-tinycnn: Tiny CNN for 8x8 digit images. 3x3 conv, 8 filters, ReLU, global avg pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exported weights: magic 0x434E4E31, d=64, H=8, C=10; float32 conv_w[8][3][3], conv_b[8], fc_w[8][10], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FILTERS, KSIZE = 8, 3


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
    assert X.shape[1] == 64 and C == 10

    rng = np.random.default_rng(SEED)
    # Normalize to [0,1]
    Xf = X.astype(np.float32) / 16.0
    N = Xf.shape[0]

    # He init for conv
    fan_in = KSIZE * KSIZE
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (FILTERS, KSIZE, KSIZE)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    # Xavier for fc
    fc_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (B, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward: im2col via stride_tricks
            x_img = x.reshape(B, 8, 8)
            x_pad = np.pad(x_img, ((0,0),(1,1),(1,1)), mode='constant')  # (B,10,10)
            from numpy.lib.stride_tricks import sliding_window_view
            patches = sliding_window_view(x_pad, (KSIZE, KSIZE), axis=(1,2))  # (B,8,8,3,3)
            patches = patches.reshape(B, 64, KSIZE*KSIZE)                    # (B,64,9)

            # Conv: (B,64,9) @ (9,8) -> (B,64,8)
            conv_out = patches @ conv_w.reshape(KSIZE*KSIZE, FILTERS) + conv_b  # (B,64,8)
            conv_out = np.maximum(conv_out, 0)  # ReLU

            # Global avg pool: (B,64,8) -> (B,8)
            pooled = conv_out.mean(axis=1)

            # FC: (B,8) @ (8,10) + (10,) -> (B,10)
            logits = pooled @ fc_w + fc_b

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B  # (B,10)

            # Backprop
            # fc gradients
            grad_fc_w = pooled.T @ probs + L2 * fc_w       # (8,10)
            grad_fc_b = probs.sum(axis=0)                  # (10,)

            # pooled gradients
            grad_pooled = probs @ fc_w.T                   # (B,8)

            # conv_out gradients (broadcast pooled grad to 64 positions)
            grad_conv_out = grad_pooled[:, None, :] / 64.0  # (B,1,8) -> (B,64,8) via broadcasting
            # ReLU mask
            grad_conv_out *= (conv_out > 0)

            # conv_w gradients: patches (B,64,9)^T @ grad_conv_out (B,64,8) -> (9,8)
            grad_conv_w = patches.transpose(0,2,1).reshape(B*64, 9).T @ grad_conv_out.reshape(B*64, FILTERS)
            grad_conv_w = grad_conv_w.T.reshape(FILTERS, KSIZE, KSIZE) + L2 * conv_w
            grad_conv_b = grad_conv_out.sum(axis=(0,1))     # (8,)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C; then conv_w, conv_b, fc_w, fc_b (all float32 LE)
    out = struct.pack("<4i", 0x434E4E31, 64, FILTERS, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels 0..16). Conv 3x3x8, ReLU, global avg pool, linear 8->10.
 * Weights format: magic 0x434E4E31, d=64, H=8, C=10; float32 conv_w[8][3][3], conv_b[8], fc_w[8][10], fc_b[10]. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (H * 3 * 3 + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float (*conv_w)[3][3] = (const float (*)[3][3])p; p += H * 3 * 3;
    const float *conv_b = p; p += H;
    const float (*fc_w)[10] = (const float (*)[10])p; p += H * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[8], scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] in float[8][8]
        float img[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                img[r][c] = xi[r * 8 + c] / 16.0f;

        // Conv + ReLU + accumulate for global avg pool
        for (int f = 0; f < H; f++) pooled[f] = 0.0f;

        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                for (int f = 0; f < H; f++) {
                    float sum = conv_b[f];
                    for (int dr = 0; dr < 3; dr++) {
                        int rr = r + dr - 1;
                        for (int dc = 0; dc < 3; dc++) {
                            int cc = c + dc - 1;
                            if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                                sum += img[rr][cc] * conv_w[f][dr][dc];
                        }
                    }
                    if (sum > 0.0f) pooled[f] += sum;
                }
            }
        }
        for (int f = 0; f < H; f++) pooled[f] /= 64.0f;  // global avg pool

        // FC layer
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < H; f++) s += pooled[f] * fc_w[f][c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```