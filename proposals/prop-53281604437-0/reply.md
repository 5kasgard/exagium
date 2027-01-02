```hypothesis
Family: label-tinycnn (1 conv layer, 32 3x3 filters, global average pooling, linear head).
Why: The 8x8 digit images have strong 2D spatial structure; weight-sharing convolutions exploit this far more parameter-efficiently than fully-connected MLPs (label-linear/mlp16) or tree ensembles (label-gbdt). ~650 params should generalize well on 2867 train samples.
Failure signal: Dev accuracy < 0.975 or instructions/item > 50000 (indicating insufficient capacity or excessive compute).
```

```python
"""label-tinycnn: Tiny CNN for 8x8 ordinal images (optdigits).
train.py card.json train.in train.key weights.bin
Architecture: Input(1,8,8) -> Conv2d(32, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(10).
Export: magic 0x434E4E31, C_in,H,W,C_out,kernel,num_classes; float32 conv_w[C_out][C_in][k][k], conv_b[C_out], fc_w[C][C_out], fc_b[C]."""
import json, math, struct, sys

import numpy as np

C_OUT = 32          # number of conv filters
KERNEL = 3          # 3x3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel=3):
    """x: (B, 1, 8, 8) -> patches: (B, 64, kernel*kernel)"""
    B = x.shape[0]
    # pad=1
    xp = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(xp, (kernel, kernel), axes=(2,3))
    # patches: (B, 1, 8, 8, 3, 3) -> (B, 8, 8, 9)
    patches = patches.reshape(B, 8, 8, kernel*kernel)
    return patches.reshape(B, 64, kernel*kernel)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 10
    assert X_bytes.shape[1] == 64
    # Normalize to [0,1]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, 1, 8, 8)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    fan_in = KERNEL * KERNEL  # 9
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (C_OUT, 1, KERNEL, KERNEL))).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C, C_OUT))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B,1,8,8)
            yy = y[idx]         # (B,)
            B = len(idx)

            # Forward
            patches = im2col(x)                 # (B, 64, 9)
            patches_flat = patches.reshape(-1, 9)  # (B*64, 9)
            conv_out_flat = patches_flat @ conv_w.reshape(C_OUT, 9).T + conv_b  # (B*64, C_OUT)
            conv_out = conv_out_flat.reshape(B, 64, C_OUT)                      # (B, 64, C_OUT)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                                    # (B, C_OUT)
            logits = pool_out @ fc_w.T + fc_b                                   # (B, C)

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)  # (B, C)

            # Backward
            # fc
            dfc_w = dlogits.T @ pool_out + L2 * fc_w       # (C, C_OUT)
            dfc_b = dlogits.sum(axis=0)                    # (C,)
            dpool = dlogits @ fc_w                         # (B, C_OUT)

            # pool -> relu
            drelu = dpool[:, None, :] / 64.0               # (B, 1, C_OUT) broadcast to (B, 64, C_OUT)
            # relu -> conv
            dconv = drelu * (conv_out > 0)                 # (B, 64, C_OUT)
            dconv_flat = dconv.reshape(-1, C_OUT)          # (B*64, C_OUT)

            # conv_w, conv_b
            dconv_w = dconv_flat.T @ patches_flat + L2 * conv_w.reshape(C_OUT, 9)  # (C_OUT, 9)
            dconv_b = dconv_flat.sum(axis=0)                                        # (C_OUT,)

            grads = [dconv_w.reshape(C_OUT, 1, KERNEL, KERNEL), dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # '1NNC'
    header = struct.pack("<7i", magic, 1, 8, 8, C_OUT, KERNEL, C)
    # conv_w: (C_OUT, 1, 3, 3) -> flatten C-contiguous
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    fc_w_bytes = fc_w.astype("<f4").tobytes()
    fc_b_bytes = fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: int32 magic(0x434E4E31), C_in,H,W,C_out,kernel,num_classes;
 * float32 conv_w[C_out][C_in][k][k], conv_b[C_out], fc_w[C][C_out], fc_b[C]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int C_in = hd[1], H = hd[2], W = hd[3], C_out = hd[4], K = hd[5], C = hd[6];
    if (C_in != 1 || H != 8 || W != 8 || K != 3 || C_out != 32 || C != 10) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 28 + 4L*(C_out*C_in*K*K + C_out + C*C_out + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *conv_w = p; p += C_out * C_in * K * K;   // [32][1][3][3] = 288
    const float *conv_b = p; p += C_out;                   // 32
    const float *fc_w = p; p += C * C_out;                 // [10][32] = 320
    const float *fc_b = p;                                 // 10

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(64 * C_out * sizeof(float)); // 8x8x32
    float *pool_out = (float *)malloc(C_out * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] in a small buffer
        float in[64];
        for (int idx = 0; idx < 64; idx++) in[idx] = xi[idx] / 16.0f;

        // Conv2d: 32 filters, 3x3, pad=1, stride=1 -> 8x8x32
        // We'll compute per filter, per output position
        for (int f = 0; f < C_out; f++) {
            const float *w = conv_w + f * 9; // 3x3
            float b = conv_b[f];
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float sum = b;
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = oy + ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = ox + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                float val = in[iy * 8 + ix];
                                sum += val * w[ky * 3 + kx];
                            }
                        }
                    }
                    // ReLU
                    conv_out[(oy * 8 + ox) * C_out + f] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // Global Average Pool: (8*8, 32) -> (32,)
        for (int f = 0; f < C_out; f++) {
            float sum = 0.0f;
            for (int s = 0; s < 64; s++) sum += conv_out[s * C_out + f];
            pool_out[f] = sum / 64.0f;
        }

        // FC: 32 -> 10
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * C_out;
            for (int f = 0; f < C_out; f++) sum += pool_out[f] * w[f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    return 0;
}
```