```hypothesis
A tiny 1-layer CNN (3x3 filters, global average pooling, linear head) exploits the 8x8 spatial structure of optdigits with weight sharing. It uses ~330 learned parameters (vs 640 for label-linear) and ~5k ops/item. Fixed hyperparams (F=16 filters, Adam lr=3e-3, 100 epochs max, seed=1) avoid tuning-split leakage. If dev accuracy ≤ 0.9613, the spatial inductive bias doesn't help at this resolution.
```
```python
"""label-cnn1: 3x3 conv + global average pooling + linear for 8x8 ordinal inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x434E4E31, d=64, H=F, C=10; float32 mean, std, filt[F][3][3], fbias[F], lw[F][C], lbias[C]."""
import json, math, struct, sys

import numpy as np

F = 16                 # number of 3x3 filters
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Global normalization (shared across positions for weight sharing)
    Xf = X.astype(np.float32)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std          # (n, 64)
    Ximg = Xn.reshape(n, 8, 8)      # (n, 8, 8)

    # Initialize filters: He init for ReLU (fan_in=9)
    scale = math.sqrt(2.0 / 9.0)
    filt = (rng.normal(0, scale, (F, 3, 3))).astype(np.float32)
    fbias = np.zeros(F, np.float32)
    lw = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lbias = np.zeros(C, np.float32)

    params = [filt, fbias, lw, lbias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Ximg[idx]           # (b, 8, 8)
            yy = y[idx]
            b = x.shape[0]

            # Forward: conv 3x3 stride 1 valid -> (b, F, 6, 6)
            conv_out = np.zeros((b, F, 6, 6), np.float32)
            for fi in range(F):
                for di in range(3):
                    for dj in range(3):
                        w = filt[fi, di, dj]
                        conv_out[:, fi] += x[:, di:di+6, dj:dj+6] * w
            conv_out += fbias.reshape(1, F, 1, 1)
            relu = np.maximum(conv_out, 0.0)

            # Global average pooling -> (b, F)
            feat = relu.mean(axis=(2, 3))

            # Linear logits
            logits = feat @ lw + lbias          # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # Backprop linear
            grad_lw = feat.T @ grad_logits + L2 * lw
            grad_lbias = grad_logits.sum(axis=0)

            # Backprop through GAP
            grad_feat = grad_logits @ lw.T                # (b, F)
            grad_relu = grad_feat[:, :, None, None] / 36.0  # (b, F, 1, 1) broadcast to (b, F, 6, 6)

            # Backprop ReLU
            grad_relu *= (relu > 0).astype(np.float32)

            # Backprop conv
            grad_filt = np.zeros_like(filt)
            grad_fbias = grad_relu.sum(axis=(0, 2, 3))
            for fi in range(F):
                for di in range(3):
                    for dj in range(3):
                        grad_filt[fi, di, dj] = (x[:, di:di+6, dj:dj+6] * grad_relu[:, fi]).sum() + L2 * filt[fi, di, dj]

            grads = [grad_filt, grad_fbias, grad_lw, grad_lbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, C
    out = struct.pack("<4i", 0x434E4E31, d, F, C)
    out += struct.pack("<2f", mean, std)
    out += filt.astype("<f4").tobytes()
    out += fbias.astype("<f4").tobytes()
    out += lw.astype("<f4").tobytes()
    out += lbias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1: 3x3 conv + global average pooling + linear.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 row-major). Output: 1 byte class. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F <= 0 || F > 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float mean = ptr[0], std = ptr[1];
    ptr += 2;
    const float *filt = ptr; ptr += F * 3 * 3;
    const float *fbias = ptr; ptr += F;
    const float *lw = ptr; ptr += F * C;
    const float *lbias = ptr; ptr += C;
    long expected = 24 + (2 + F*9 + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[64], logits[10], conv[6][6];
    unsigned char img[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(img, xi, 64);

        // Normalize and compute conv for each filter
        for (int fi = 0; fi < F; fi++) {
            // 6x6 valid positions
            for (int y = 0; y < 6; y++) {
                for (int x_ = 0; x_ < 6; x_++) {
                    float sum = fbias[fi];
                    for (int dy = 0; dy < 3; dy++) {
                        for (int dx = 0; dx < 3; dx++) {
                            int idx = (y + dy) * 8 + (x_ + dx);
                            float val = (img[idx] - mean) / std;
                            sum += val * filt[fi * 9 + dy * 3 + dx];
                        }
                    }
                    conv[y][x_] = sum > 0.0f ? sum : 0.0f;
                }
            }
            // Global average pooling
            float acc = 0.0f;
            for (int y = 0; y < 6; y++)
                for (int x_ = 0; x_ < 6; x_++)
                    acc += conv[y][x_];
            feat[fi] = acc / 36.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lbias[c];
            for (int fi = 0; fi < F; fi++)
                sum += feat[fi] * lw[fi * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```