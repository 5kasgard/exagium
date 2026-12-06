```hypothesis
Family: label-cnn8 (tiny CNN: 8 3x3 filters, global average pooling, linear).
Why: The 8x8 digit images have strong 2D spatial structure that linear models ignore. A single convolutional layer with few filters captures local patterns (strokes, curves) at very low parameter count (~170) and inference cost (~5k FLOPs/item). This should beat label-linear (0.9613) and approach label-gbdt (0.9791) while being faster than MLPs.
Failure: If dev accuracy ≤ 0.97, the spatial inductive bias is insufficient for this dataset.
```

```python
"""label-cnn8: tiny CNN for 8x8 ordinal pixel counts (0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: Conv2d(1->8, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->10).
Weights exported as float32 little-endian: magic 0x434E4E31, then
conv_w[8,1,3,3], conv_b[8], fc_w[10,8], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 10
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [0,1] and reshape to (N,1,8,8)
    X = (X.astype(np.float32) / 16.0).reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)

    # He initialization for conv
    fan_in = 1 * 3 * 3
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (8, 1, 3, 3))).astype(np.float32)
    conv_b = np.zeros(8, np.float32)
    # Xavier for fc
    fc_w = (rng.normal(0, math.sqrt(2.0 / (8 + C)), (C, 8))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Helpers
    def conv_forward(x, w, b):
        # x: (N,1,8,8), w: (8,1,3,3), b: (8,)
        N = x.shape[0]
        out = np.zeros((N, 8, 8, 8), np.float32)  # N, C_out, H, W
        for n in range(N):
            for oc in range(8):
                for i in range(8):
                    for j in range(8):
                        val = b[oc]
                        for di in (-1, 0, 1):
                            for dj in (-1, 0, 1):
                                ii, jj = i + di, j + dj
                                if 0 <= ii < 8 and 0 <= jj < 8:
                                    val += x[n, 0, ii, jj] * w[oc, 0, di+1, dj+1]
                        out[n, oc, i, j] = val
        return out

    def relu(x):
        return np.maximum(x, 0)

    def gap_forward(x):
        # x: (N,8,8,8) -> (N,8)
        return x.mean(axis=(2,3))

    def linear_forward(x, w, b):
        # x: (N,8), w: (10,8), b: (10,)
        return x @ w.T + b

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        probs[np.arange(len(y)), y] -= 1.0
        probs /= len(y)
        return loss, probs

    def conv_backward(x, w, b, grad_out):
        # grad_out: (N,8,8,8)
        N = x.shape[0]
        grad_w = np.zeros_like(w)
        grad_b = np.zeros_like(b)
        grad_x = np.zeros_like(x)
        for n in range(N):
            for oc in range(8):
                for i in range(8):
                    for j in range(8):
                        g = grad_out[n, oc, i, j]
                        grad_b[oc] += g
                        for di in (-1, 0, 1):
                            for dj in (-1, 0, 1):
                                ii, jj = i + di, j + dj
                                if 0 <= ii < 8 and 0 <= jj < 8:
                                    grad_w[oc, 0, di+1, dj+1] += g * x[n, 0, ii, jj]
                                    grad_x[n, 0, ii, jj] += g * w[oc, 0, di+1, dj+1]
        return grad_x, grad_w, grad_b

    def relu_backward(x, grad_out):
        return grad_out * (x > 0)

    def gap_backward(grad_out, N):
        # grad_out: (N,8) -> (N,8,8,8)
        return np.repeat(np.repeat(grad_out[:, :, None, None], 8, axis=2), 8, axis=3) / 64.0

    def linear_backward(x, w, b, grad_out):
        # x: (N,8), w: (10,8), grad_out: (N,10)
        grad_w = grad_out.T @ x
        grad_b = grad_out.sum(axis=0)
        grad_x = grad_out @ w
        return grad_x, grad_w, grad_b

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]

            # Forward
            conv_out = conv_forward(xb, conv_w, conv_b)
            relu_out = relu(conv_out)
            gap_out = gap_forward(relu_out)
            logits = linear_forward(gap_out, fc_w, fc_b)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # L2 regularization
            loss += 0.5 * L2 * (np.sum(conv_w**2) + np.sum(fc_w**2))

            # Backward
            grad_gap, grad_fc_w, grad_fc_b = linear_backward(gap_out, fc_w, fc_b, grad_logits)
            grad_fc_w += L2 * fc_w
            grad_relu = gap_backward(grad_gap, len(idx))
            grad_conv_out = relu_backward(relu_out, grad_relu)
            grad_x, grad_conv_w, grad_conv_b = conv_backward(xb, conv_w, conv_b, grad_conv_out)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

            conv_w, conv_b, fc_w, fc_b = params

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<I", magic)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn8 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output record: 1 byte class 0..9. */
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
    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    const float *p = (const float *)(wb + 4);
    const float *conv_w = p; p += 8*1*3*3;          // 72
    const float *conv_b = p; p += 8;                // 8
    const float *fc_w = p; p += 10*8;               // 80
    const float *fc_b = p; p += 10;                 // 10
    if ((const unsigned char *)p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[8][8][8];   // [oc][i][j]
    float relu_out[8][8][8];
    float gap_out[8];
    float logits[10];

    for (long idx = 0; idx < N; idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", idx, k); return 3; }

        // Normalize to float[8][8]
        float in[8][8];
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                in[i][j] = xi[i*8 + j] / 16.0f;

        // Conv + bias
        for (int oc = 0; oc < 8; oc++) {
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    float val = conv_b[oc];
                    for (int di = -1; di <= 1; di++) {
                        for (int dj = -1; dj <= 1; dj++) {
                            int ii = i + di, jj = j + dj;
                            if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) {
                                val += in[ii][jj] * conv_w[((oc*1 + 0)*3 + (di+1))*3 + (dj+1)];
                            }
                        }
                    }
                    conv_out[oc][i][j] = val;
                }
            }
        }

        // ReLU
        for (int oc = 0; oc < 8; oc++)
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    relu_out[oc][i][j] = fmaxf(conv_out[oc][i][j], 0.0f);

        // Global average pooling
        for (int oc = 0; oc < 8; oc++) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    sum += relu_out[oc][i][j];
            gap_out[oc] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < 10; c++) {
            float val = fc_b[c];
            for (int f = 0; f < 8; f++)
                val += gap_out[f] * fc_w[c*8 + f];
            logits[c] = val;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```