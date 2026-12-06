```hypothesis
A tiny CNN (label-cnn) with one 3x3 convolution (8 filters, ReLU, 2x2 max-pool) and a 128→10 fully-connected layer.
The 8×8 ordinal pixels suit local filters; pooling gives translation invariance. Parameters ≈1.4K, so inference is fast.
If dev accuracy ≤0.9613 (label-linear) or CPU cost ≥label-linear, the family does not justify itself.
```
```python
"""label-cnn: tiny CNN for 8x8 ordinal pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: 8x3x3 conv (pad=1) -> ReLU -> 2x2 maxpool -> FC(128->10).
Weights file: magic 0x434E4E31, d=64, H1=8, K=3, P=2, C=10;
float32 arrays: conv_w[H1][1][K][K], conv_b[H1], fc_w[128][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 64, 600000, 100
K, P, H1, C = 3, 2, 8, 10  # kernel, pool, conv filters, classes
CONV_OUT = 8  # 8x8 after padding=1
POOL_OUT = CONV_OUT // P  # 4x4
FLAT = POOL_OUT * POOL_OUT * H1  # 4*4*8=128


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k, pad):
    """x: (N, H, W, C) -> (N, H_out, W_out, C*k*k)"""
    N, H, W, C = x.shape
    H_out = H + 2 * pad - k + 1
    W_out = W + 2 * pad - k + 1
    x_pad = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant")
    col = np.zeros((N, H_out, W_out, C * k * k), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            col[:, :, :, i * k + j::k * k] = x_pad[:, i:i + H_out, j:j + W_out, :].reshape(N, H_out, W_out, C)
    return col.reshape(N, H_out * W_out, C * k * k)


def maxpool2d(x, p):
    """x: (N, H, W, C) -> (N, H//p, W//p, C)"""
    N, H, W, C = x.shape
    x = x.reshape(N, H // p, p, W // p, p, C)
    return x.max(axis=(2, 4))


def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) int. Returns dlogits (N, C)."""
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(n, 8, 8, 1)  # normalize to [0,1]

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / (1 * K * K)), (H1, 1, K, K)).astype(np.float32)
    conv_b = np.zeros(H1, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / FLAT), (FLAT, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            bsz = x.shape[0]

            # Forward
            col = im2col(x, K, 1)  # (b, 64, 9)
            conv_w_flat = conv_w.reshape(H1, -1).T  # (9, 8)
            conv_out = col @ conv_w_flat + conv_b  # (b, 64, 8)
            conv_out = np.maximum(conv_out, 0).reshape(bsz, 8, 8, H1)
            pool_out = maxpool2d(conv_out, P).reshape(bsz, FLAT)
            logits = pool_out @ fc_w + fc_b

            # Backward
            dlogits = softmax_cross_entropy_grad(logits, yy)  # (b, C)
            dfc_w = pool_out.T @ dlogits  # (FLAT, C)
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T  # (b, FLAT)
            dpool = dpool.reshape(bsz, 4, 4, H1)
            # maxpool backward
            dconv = np.zeros_like(conv_out)
            for i in range(P):
                for j in range(P):
                    mask = (conv_out[:, i::P, j::P, :] == dpool[:, :, :, None, None, :])
            # simpler: use argmax indices from forward? Recompute:
            dconv = np.zeros_like(conv_out)
            for bi in range(bsz):
                for ci in range(H1):
                    for pi in range(4):
                        for pj in range(4):
                            window = conv_out[bi, pi*P:(pi+1)*P, pj*P:(pj+1)*P, ci]
                            max_pos = np.unravel_index(window.argmax(), (P, P))
                            dconv[bi, pi*P+max_pos[0], pj*P+max_pos[1], ci] = dpool[bi, pi, pj, ci]
            dconv_flat = dconv.reshape(bsz, 64, H1)
            dcol = dconv_flat @ conv_w_flat.T  # (b, 64, 9)
            dconv_w_flat = col.transpose(0, 2, 1) @ dconv_flat  # (9, 8) summed over batch
            dconv_w = dconv_w_flat.T.reshape(H1, 1, K, K)
            dconv_b = dconv_flat.sum(axis=(0, 1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x434E4E31  # "CNN1" little-endian
    header = struct.pack("<7i", magic, 64, H1, K, P, C, FLAT)
    body = (conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels 0..16). Output: one byte class 0..9.
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, H1=8, K=3, P=2, C=10, FLAT=128
 *   float conv_w[H1][1][K][K] (72), conv_b[H1] (8)
 *   float fc_w[FLAT][C] (1280), fc_b[C] (10)
 * Total floats = 1370, total bytes = 16 + 1370*4 = 5496. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static float *slurp_floats(const char *p, long *n_floats) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    int32_t *hdr = (int32_t *)buf;
    if (sz < 28 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); exit(3); }
    int d = hdr[1], H1 = hdr[2], K = hdr[3], P = hdr[4], C = hdr[5], FLAT = hdr[6];
    if (d != 64 || H1 != 8 || K != 3 || P != 2 || C != 10 || FLAT != 128) {
        fprintf(stderr, "bad dims\n"); exit(3);
    }
    long expected = 28 + 1370L * 4;
    if (sz != expected) { fprintf(stderr, "bad size %ld != %ld\n", sz, expected); exit(3); }
    float *w = (float *)(buf + 28);
    *n_floats = 1370;
    return w;  // caller must free(buf) via w[-7]? We'll keep buf pointer separately.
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
    long nx = 0, N = atol(argv[3]);
    long n_floats;
    unsigned char *wbuf = NULL;
    float *w = slurp_floats(argv[1], &n_floats);
    // w points inside wbuf; we need wbuf to free later. Retrieve it:
    wbuf = (unsigned char *)w - 28;

    const float *conv_w = w;                       // 8*1*3*3 = 72
    const float *conv_b = w + 72;                  // 8
    const float *fc_w = w + 72 + 8;                // 128*10 = 1280
    const float *fc_b = w + 72 + 8 + 1280;         // 10

    unsigned char *x = N ? slurp_floats(argv[2], &nx) : NULL;  // reuse slurp_floats just to read bytes
    // Actually slurp_floats expects weights format; write a separate read for input.
    free(wbuf); wbuf = NULL;
    FILE *fx = fopen(argv[2], "rb");
    if (!fx) { perror(argv[2]); exit(3); }
    fseek(fx, 0, SEEK_END); nx = ftell(fx); fseek(fx, 0, SEEK_SET);
    x = malloc(nx ? nx : 1);
    if (fread(x, 1, nx, fx) != (size_t)nx) { fprintf(stderr, "short read %s\n", argv[2]); exit(3); }
    fclose(fx);

    long pos = 0;
    float *conv_out = malloc(64 * 8 * sizeof(float));  // 8x8x8
    float *pool_out = malloc(4 * 4 * 8 * sizeof(float));
    float *fc_in = malloc(128 * sizeof(float));
    float *logits = malloc(10 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] in a 8x8x1 array
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r * 8 + c] / 16.0f;

        // Convolution: 8 filters, 3x3, pad=1 -> 8x8x8
        for (int f = 0; f < 8; f++) {
            const float *kw = conv_w + f * 9;
            float bias = conv_b[f];
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = bias;
                    for (int kr = 0; kr < 3; kr++) {
                        int rr = r + kr - 1;
                        for (int kc = 0; kc < 3; kc++) {
                            int cc = c + kc - 1;
                            if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                                sum += in[rr][cc] * kw[kr * 3 + kc];
                        }
                    }
                    conv_out[(r * 8 + c) * 8 + f] = sum > 0 ? sum : 0;  // ReLU
                }
            }
        }

        // MaxPool 2x2 -> 4x4x8
        for (int f = 0; f < 8; f++) {
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) {
                    float m = conv_out[((r*2) * 8 + c*2) * 8 + f];
                    float v = conv_out[((r*2) * 8 + c*2+1) * 8 + f]; if (v > m) m = v;
                    v = conv_out[((r*2+1) * 8 + c*2) * 8 + f]; if (v > m) m = v;
                    v = conv_out[((r*2+1) * 8 + c*2+1) * 8 + f]; if (v > m) m = v;
                    pool_out[(r * 4 + c) * 8 + f] = m;
                }
            }
        }

        // Flatten to 128
        memcpy(fc_in, pool_out, 128 * sizeof(float));

        // FC: 128 -> 10
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < 128; j++)
                sum += fc_in[j] * fc_w[j * 10 + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x);
    free(conv_out);
    free(pool_out);
    free(fc_in);
    free(logits);
    return 0;
}
```