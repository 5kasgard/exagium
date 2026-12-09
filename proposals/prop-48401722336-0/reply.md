```hypothesis
Family: label-tinycnn (tiny convolutional network).
Why: 8×8 handwritten digits exhibit local spatial correlations; a single 3×3 convolutional layer with 8 filters followed by a fully-connected layer can capture these patterns more effectively than a linear model, while staying lightweight.
Failure signal: dev accuracy ≤ 0.9613 (label-linear baseline) or CPU cost > 10k instructions/item.
```
```python
"""label-tinycnn: one 3×3 conv layer (8 filters) + ReLU + FC to 10 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x434E4E54, version=1, H=8, W=8, C=1, F=8, K=3, S=1, P=0, ncls=10
  float32 mean[64], std[64]
  float32 conv_w[F][C][K][K] (8*1*3*3=72), conv_b[F] (8)
  float32 fc_w[F*OH*OW][ncls] (8*6*6*10=2880), fc_b[ncls] (10)
where OH=OW=(H+2P-K)/S+1 = 6.
"""
import json, math, struct, sys
import numpy as np

SEED = 1
CONV_FILTERS = 8
CONV_KERNEL = 3
CONV_STRIDE = 1
CONV_PAD = 0
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
MAGIC = 0x434E4E54  # 'TNNC'
VERSION = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, stride, pad):
    """x: (N, C, H, W) -> (N*OH*OW, C*kh*kw)"""
    N, C, H, W = x.shape
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    if pad:
        x = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    cols = []
    for y in range(0, OH*stride, stride):
        for x_ in range(0, OW*stride, stride):
            patch = x[:, :, y:y+kh, x_:x_+kw]
            cols.append(patch.reshape(N, -1))
    return np.concatenate(cols, axis=1).reshape(-1, C*kh*kw), (N, OH, OW)

def col2im(cols, x_shape, kh, kw, stride, pad):
    """cols: (N*OH*OW, C*kh*kw) -> (N, C, H, W)"""
    N, C, H, W = x_shape
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    dx = np.zeros((N, C, H + 2*pad, W + 2*pad), dtype=cols.dtype)
    col = cols.reshape(N, OH, OW, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    for y in range(kh):
        y_max = y + OH*stride
        for x_ in range(kw):
            x_max = x_ + OW*stride
            dx[:, :, y:y_max:stride, x_:x_max:stride] += col[:, :, y, x_, :, :]
    if pad:
        dx = dx[:, :, pad:-pad, pad:-pad]
    return dx

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 10

    # Per-pixel normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).reshape(n, 1, 8, 8)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    fan_in_conv = CONV_FILTERS * CONV_KERNEL * CONV_KERNEL  # actually C*K*K
    W_conv = (rng.uniform(-1, 1, (CONV_FILTERS, 1, CONV_KERNEL, CONV_KERNEL)) *
              math.sqrt(6.0 / (1 * CONV_KERNEL * CONV_KERNEL))).astype(np.float32)
    b_conv = np.zeros(CONV_FILTERS, dtype=np.float32)
    OH = OW = (8 + 2*CONV_PAD - CONV_KERNEL)//CONV_STRIDE + 1  # 6
    fc_in = CONV_FILTERS * OH * OW  # 288
    W_fc = (rng.uniform(-1, 1, (fc_in, 10)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    b_fc = np.zeros(10, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    grads = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, 1, 8, 8)
        B = X_batch.shape[0]
        cols, _ = im2col(X_batch, CONV_KERNEL, CONV_KERNEL, CONV_STRIDE, CONV_PAD)  # (B*OH*OW, 9)
        conv_out = (cols @ W_conv.reshape(CONV_FILTERS, -1).T).reshape(B, OH, OW, CONV_FILTERS).transpose(0, 3, 1, 2)  # (B, F, OH, OW)
        conv_out += b_conv.reshape(1, -1, 1, 1)
        relu_out = np.maximum(conv_out, 0)
        flat = relu_out.reshape(B, -1)
        logits = flat @ W_fc + b_fc
        return logits, flat, relu_out, conv_out, cols

    def backward(X_batch, y_batch, logits, flat, relu_out, conv_out, cols):
        B = X_batch.shape[0]
        # dlogits: (B, 10)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dlogits = probs / B

        # FC grads
        dW_fc = flat.T @ dlogits + 2 * L2 * W_fc
        db_fc = dlogits.sum(axis=0)
        dflat = dlogits @ W_fc.T  # (B, 288)

        # ReLU grad
        drelu = dflat.reshape(B, CONV_FILTERS, OH, OW) * (conv_out > 0)

        # Conv grads
        db_conv = drelu.sum(axis=(0, 2, 3))
        # dW_conv: (F, 1, K, K) = sum over batch and positions of drelu * input_patch
        # Use im2col: X_batch -> cols (B*OH*OW, 9), drelu_reshaped (B*OH*OW, F)
        drelu_flat = drelu.transpose(0, 2, 3, 1).reshape(-1, CONV_FILTERS)  # (B*OH*OW, F)
        dW_conv = (cols.T @ drelu_flat).T.reshape(CONV_FILTERS, 1, CONV_KERNEL, CONV_KERNEL) + 2 * L2 * W_conv

        return [dW_conv, db_conv, dW_fc, db_fc]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X[idx], y[idx]
            logits, flat, relu_out, conv_out, cols = forward(X_batch)
            batch_grads = backward(X_batch, y_batch, logits, flat, relu_out, conv_out, cols)
            t += 1
            for i, (p, g) in enumerate(zip(params, batch_grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    W_conv, b_conv, W_fc, b_fc = params
    header = struct.pack("<10i", MAGIC, VERSION, 8, 8, 1, CONV_FILTERS, CONV_KERNEL, CONV_STRIDE, CONV_PAD, 10)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels, row-major, values 0..16).
 * Output record: 1 byte class (0..9). */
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
    if (nw < 40) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E54 || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int H = hd[2], W = hd[3], C = hd[4], F = hd[5], K = hd[6], S = hd[7], P = hd[8], ncls = hd[9];
    if (H != 8 || W != 8 || C != 1 || F != 8 || K != 3 || S != 1 || P != 0 || ncls != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int OH = (H + 2*P - K)/S + 1;  // 6
    int OW = OH;
    int fc_in = F * OH * OW;        // 288
    long expected = 40 + 4L*(64 + 64 + F*C*K*K + F + fc_in*ncls + ncls);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 10);
    const float *mean = ptr; ptr += 64;
    const float *std  = ptr; ptr += 64;
    const float *conv_w = ptr; ptr += F*C*K*K;  // 8*1*3*3=72
    const float *conv_b = ptr; ptr += F;        // 8
    const float *fc_w   = ptr; ptr += fc_in*ncls; // 288*10=2880
    const float *fc_b   = ptr;                  // 10

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_img = malloc(H*W*sizeof(float));
    float *conv_out = malloc(F*OH*OW*sizeof(float));
    float *fc_in = malloc(fc_in*sizeof(float));
    float *logits = malloc(ncls*sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Normalize and lay out as HxW (row-major)
        for (int p = 0; p < 64; p++) in_img[p] = (xi[p] - mean[p]) / std[p];

        // Convolution: 8 filters, 3x3, stride 1, pad 0
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f*C*K*K;
            float bias = conv_b[f];
            for (int oh = 0; oh < OH; oh++) {
                for (int ow = 0; ow < OW; ow++) {
                    float sum = bias;
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw_ = 0; kw_ < K; kw_++) {
                            int ih = oh + kh;
                            int iw = ow + kw_;
                            float val = in_img[ih*W + iw];
                            sum += val * kw[kh*K + kw_];
                        }
                    }
                    conv_out[f*OH*OW + oh*OW + ow] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // Flatten conv_out (already contiguous: F*OH*OW)
        memcpy(fc_in, conv_out, fc_in*sizeof(float));

        // Fully connected
        for (int c = 0; c < ncls; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < fc_in; j++) sum += fc_in[j] * fc_w[j*ncls + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < ncls; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```