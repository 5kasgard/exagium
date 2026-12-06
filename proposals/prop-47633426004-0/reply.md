```hypothesis
Family: label-cnn (small convolutional network). The 8x8 digit images have strong local spatial structure; a 3x3 convolution with 8 filters captures strokes and loops better than a linear model on flattened pixels. Inference cost stays low because the convolution is over 64 bytes with 8 tiny filters (72 weights) followed by a 288→10 dense layer. If dev accuracy does not exceed label-linear (0.9613), the spatial prior is not helping or the model is too small.
```
```python
"""label-cnn: small CNN for 8x8 optdigits (ordinal pixels 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-pixel z-score -> 8x8x1 -> Conv3x3 (8 filters, no pad, stride 1) -> ReLU -> Flatten (6x6x8=288) -> Dense(10) -> softmax.
Weights format (little-endian):
  magic 0x434E4E31 ('CNN1'), d=64, H=8, C=10
  float32 mean[64], std[64]
  float32 conv_w[8][3][3], conv_b[8]
  float32 dense_w[288][10], dense_b[10]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]          # 64
    rng = np.random.default_rng(SEED)

    # per-pixel z-score (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32).reshape(-1, 1, 8, 8)   # N,1,8,8

    # He init for conv (fan_in=9), Xavier for dense
    conv_w = (rng.normal(0, math.sqrt(2.0 / 9), (8, 1, 3, 3))).astype(np.float32)
    conv_b = np.zeros(8, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / 288), (288, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv_forward(x):          # x: N,1,8,8 -> N,8,6,6
        N = x.shape[0]
        out = np.zeros((N, 8, 6, 6), np.float32)
        for i in range(6):
            for j in range(6):
                patch = x[:, :, i:i+3, j:j+3]          # N,1,3,3
                out[:, :, i, j] = np.einsum('nchw,ochw->no', patch, conv_w) + conv_b
        return out

    def conv_backward(gy, x):     # gy: N,8,6,6  x: N,1,8,8
        N = x.shape[0]
        gw = np.zeros_like(conv_w)
        gb = gy.sum(axis=(0,2,3))
        gx = np.zeros_like(x)
        for i in range(6):
            for j in range(6):
                patch = x[:, :, i:i+3, j:j+3]          # N,1,3,3
                gw += np.einsum('nchw,no->ochw', patch, gy[:, :, i, j])
                gx[:, :, i:i+3, j:j+3] += np.einsum('no,ochw->nchw', gy[:, :, i, j], conv_w)
        return gw, gb, gx

    def dense_forward(h):         # h: N,288
        return h @ dense_w + dense_b

    def dense_backward(gz, h):    # gz: N,C  h: N,288
        gw = h.T @ gz
        gb = gz.sum(axis=0)
        gh = gz @ dense_w.T
        return gw, gb, gh

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]

            # forward
            h1 = conv_forward(xb)                # N,8,6,6
            h1r = np.maximum(h1, 0)
            h2 = h1r.reshape(len(yb), -1)        # N,288
            logits = dense_forward(h2)           # N,10

            # backward
            gz = softmax_grad(logits, yb)        # N,10
            gw_d, gb_d, gh2 = dense_backward(gz, h2)
            gh1r = gh2.reshape(h1r.shape)        # N,8,6,6
            gh1 = gh1r * (h1 > 0)
            gw_c, gb_c, gx = conv_backward(gh1, xb)

            grads = [gw_c + L2 * conv_w, gb_c + L2 * conv_b,
                     gw_d + L2 * dense_w, gb_d + L2 * dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, H, C
    out = struct.pack("<4i", 0x434E4E31, d, 8, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels). Output: one byte class 0..9.
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d=64, H=8, C=10
 *   float32 mean[64], std[64]
 *   float32 conv_w[8][3][3], conv_b[8]
 *   float32 dense_w[288][10], dense_b[10] */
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
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 16 + 4L * (2*d + H*9 + H + 288*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + H * 9;
    const float *dense_w = conv_b + H;
    const float *dense_b = dense_w + 288 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_img = malloc(64 * sizeof(float));
    float *conv_out = malloc(8 * 6 * 6 * sizeof(float));
    float *dense_in = malloc(288 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int p = 0; p < 64; p++) in_img[p] = (xi[p] - mean[p]) / std[p];

        // conv 3x3, 8 filters, no pad, stride 1 -> 6x6
        for (int f = 0; f < 8; f++) {
            const float *w = conv_w + f * 9;
            float b = conv_b[f];
            for (int yy = 0; yy < 6; yy++) {
                for (int xx = 0; xx < 6; xx++) {
                    float sum = b;
                    for (int dy = 0; dy < 3; dy++) {
                        for (int dx = 0; dx < 3; dx++) {
                            int idx = ((yy + dy) * 8 + (xx + dx));
                            sum += in_img[idx] * w[dy * 3 + dx];
                        }
                    }
                    conv_out[(f * 6 + yy) * 6 + xx] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // flatten conv_out (8,6,6) -> dense_in (288)
        memcpy(dense_in, conv_out, 288 * sizeof(float));

        // dense 288 -> 10
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int j = 0; j < 288; j++) sum += dense_in[j] * dense_w[j * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```