```hypothesis
label-tinyconv: Tiny CNN (3x3 conv, 8 filters, global avg pool, linear) exploiting 2D structure of 8x8 digits.
Should beat label-linear (0.9613) by capturing local stroke patterns with minimal params (~300).
Fails if dev accuracy ≤0.962 or inference cost exceeds label-linear (5059 Ir/item).
```
```python
import json, math, struct, sys
import numpy as np

C_OUT = 8
KERNEL = 3
PAD = 1
STRIDE = 1
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x):
    b, c, h, w = x.shape
    out_h = (h + 2*PAD - KERNEL) // STRIDE + 1
    out_w = (w + 2*PAD - KERNEL) // STRIDE + 1
    x_pad = np.pad(x, ((0,0),(0,0),(PAD,PAD),(PAD,PAD)), mode='constant')
    col = np.zeros((b, out_h, out_w, c * KERNEL * KERNEL), np.float32)
    for i in range(out_h):
        for j in range(out_w):
            col[:, i, j] = x_pad[:, :, i*STRIDE:i*STRIDE+KERNEL, j*STRIDE:j*STRIDE+KERNEL].reshape(b, -1)
    return col.reshape(-1, c * KERNEL * KERNEL)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64
    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)
    X_img = X_norm.reshape(n, 1, 8, 8)

    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL * KERNEL)), (C_OUT, 1, KERNEL, KERNEL)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_col_shape = (C_OUT, 9)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_img[idx]
            yy = y[idx]
            b = x.shape[0]

            col = im2col(x)
            W_col = W_conv.reshape(W_col_shape)
            conv_flat = col @ W_col.T
            conv_out = conv_flat.reshape(b, 8, 8, C_OUT).transpose(0, 3, 1, 2)
            conv_out += b_conv[None, :, None, None]
            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=(2,3))
            logits = gap_out @ W_fc + b_fc

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            dW_fc = gap_out.T @ probs + L2 * W_fc
            db_fc = probs.sum(0) + L2 * b_fc
            dgap = probs @ W_fc.T
            drelu = dgap[:, :, None, None] * (relu_out > 0)
            dconv_flat = drelu.transpose(0, 2, 3, 1).reshape(-1, C_OUT)
            dW_col = dconv_flat.T @ col + L2 * W_col
            db_conv = dconv_flat.sum(0) + L2 * b_conv

            grads = [dW_col.reshape(W_conv.shape), db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    magic = 0x54434E31
    out = struct.pack("<4i", magic, d, C_OUT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_out = hd[2], C = hd[3];
    if (d != 64 || C_out != 8 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (64 * 2 + 8 * 9 + 8 + 8 * 10 + 10);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += 64;
    const float *sd = p; p += 64;
    const float *W_conv = p; p += 8 * 9;
    const float *b_conv = p; p += 8;
    const float *W_fc = p; p += 8 * 10;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in = malloc(64 * sizeof(float));
    float *conv = malloc(8 * 8 * 8 * sizeof(float));
    float *gap = malloc(8 * sizeof(float));
    float *scores = malloc(10 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) in[j] = (xi[j] - mu[j]) / sd[j];

        for (int c = 0; c < 8; c++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float acc = b_conv[c];
                    for (int kh = 0; kh < 3; kh++) {
                        for (int kw = 0; kw < 3; kw++) {
                            int hy = y + kh - 1;
                            int wx = x_ + kw - 1;
                            if (hy >= 0 && hy < 8 && wx >= 0 && wx < 8) {
                                acc += in[hy * 8 + wx] * W_conv[(c * 9) + kh * 3 + kw];
                            }
                        }
                    }
                    conv[(c * 64) + y * 8 + x_] = acc > 0 ? acc : 0;
                }
            }
        }

        for (int c = 0; c < 8; c++) {
            float sum = 0;
            for (int p = 0; p < 64; p++) sum += conv[c * 64 + p];
            gap[c] = sum / 64.0f;
        }

        for (int cls = 0; cls < 10; cls++) {
            float acc = b_fc[cls];
            for (int c = 0; c < 8; c++) acc += gap[c] * W_fc[c * 10 + cls];
            scores[cls] = acc;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < 10; cls++) if (scores[cls] > scores[best]) best = cls;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```