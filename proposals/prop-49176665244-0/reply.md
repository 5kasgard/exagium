```hypothesis
Family: label-cnn8. A tiny 8x8 convolutional network (3x3 conv, 8 channels, global average pooling, linear) exploits spatial locality in the 8x8 digit images. It has ~170 parameters, so it trains fast on 2867 samples and should exceed label-linear's 0.9613 accuracy while staying near its inference cost. Failure: dev accuracy ≤ 0.9613 or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x): return np.maximum(x, 0)
def relu_grad(x): return (x > 0).astype(np.float32)
def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def conv2d_forward(x, w, b, pad=1):
    # x: (N, 1, 8, 8), w: (8, 1, 3, 3), b: (8,)
    N = x.shape[0]
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    out = np.zeros((N, 8, 8, 8), dtype=np.float32)
    for c in range(8):
        for i in range(8):
            for j in range(8):
                patch = x_pad[:, 0, i:i+3, j:j+3]  # (N,3,3)
                out[:, c, i, j] = np.sum(patch * w[c, 0], axis=(1,2)) + b[c]
    return out  # (N, 8, 8, 8)

def conv2d_backward(grad_out, x, w, pad=1):
    # grad_out: (N, 8, 8, 8), x: (N, 1, 8, 8), w: (8, 1, 3, 3)
    N = x.shape[0]
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    grad_w = np.zeros_like(w)
    grad_b = np.zeros(8, dtype=np.float32)
    grad_x_pad = np.zeros_like(x_pad)
    for c in range(8):
        grad_b[c] = grad_out[:, c].sum()
        for i in range(8):
            for j in range(8):
                g = grad_out[:, c, i, j]  # (N,)
                patch = x_pad[:, 0, i:i+3, j:j+3]  # (N,3,3)
                grad_w[c, 0] += (g[:, None, None] * patch).sum(axis=0)
                grad_x_pad[:, 0, i:i+3, j:j+3] += g[:, None, None] * w[c, 0]
    grad_x = grad_x_pad[:, :, pad:-pad, pad:-pad]
    return grad_x, grad_w, grad_b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N = X.shape[0]

    # Normalize to [0,1]
    X = X.astype(np.float32) / 16.0
    X = X.reshape(N, 1, 8, 8)

    # Split: last 20% for validation
    n_val = int(N * VAL_FRACTION)
    n_train = N - n_val
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_val:]

    rng = np.random.default_rng(SEED)
    # He initialization for conv
    w_conv = rng.normal(0, math.sqrt(2.0 / 9), (8, 1, 3, 3)).astype(np.float32)
    b_conv = np.zeros(8, dtype=np.float32)
    # Xavier for fc
    w_fc = rng.normal(0, math.sqrt(2.0 / 8), (C, 8)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [w_conv, b_conv, w_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_val_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            x = X_train[idx]
            yy = y_train[idx]

            # Forward
            conv_out = conv2d_forward(x, w_conv, b_conv)
            h = relu(conv_out)
            pool = h.mean(axis=(2,3))  # (B, 8)
            logits = pool @ w_fc.T + b_fc
            probs = softmax(logits)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # Backward fc
            grad_w_fc = grad_logits.T @ pool + L2 * w_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ w_fc

            # Backward pool -> h
            grad_h = np.repeat(np.repeat(grad_pool[:, :, None, None] / 64.0, 8, axis=2), 8, axis=3)

            # Backward ReLU
            grad_conv = grad_h * relu_grad(conv_out)

            # Backward conv
            grad_x, grad_w_conv, grad_b_conv = conv2d_backward(grad_conv, x, w_conv)

            grads = [grad_w_conv, grad_b_conv, grad_w_fc, grad_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        conv_out = conv2d_forward(X_val, w_conv, b_conv)
        h = relu(conv_out)
        pool = h.mean(axis=(2,3))
        logits = pool @ w_fc.T + b_fc
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Export best weights
    w_conv, b_conv, w_fc, b_fc = best_params
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<8i", magic, 8, 8, 1, 3, 8, 1, 1, C)
    # Layout: w_conv (8,1,3,3), b_conv (8), w_fc (C,8), b_fc (C)
    body = (w_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            w_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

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
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], W = hd[2], C_in = hd[3], K = hd[4], C_out = hd[5], stride = hd[6], pad = hd[7], C = hd[8];
    if (H != 8 || W != 8 || C_in != 1 || K != 3 || C_out != 8 || stride != 1 || pad != 1 || C != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 36 + 4 * (8*1*3*3 + 8 + 10*8 + 10);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w_conv = (const float *)(hd + 9);
    const float *b_conv = w_conv + 8*1*3*3;
    const float *w_fc = b_conv + 8;
    const float *b_fc = w_fc + 10*8;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[8][8][8];
    float pool[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Input: 8x8, normalize to [0,1]
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r*8 + c] / 16.0f;

        // Convolution + bias + ReLU
        for (int oc = 0; oc < 8; oc++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = b_conv[oc];
                    for (int kr = 0; kr < 3; kr++) {
                        int ir = r + kr - 1;
                        for (int kc = 0; kc < 3; kc++) {
                            int ic = c + kc - 1;
                            float val = (ir >= 0 && ir < 8 && ic >= 0 && ic < 8) ? in[ir][ic] : 0.0f;
                            sum += val * w_conv[((oc * 1 + 0) * 3 + kr) * 3 + kc];
                        }
                    }
                    conv_out[oc][r][c] = sum > 0 ? sum : 0;
                }
            }
        }

        // Global average pooling
        for (int oc = 0; oc < 8; oc++) {
            float sum = 0;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += conv_out[oc][r][c];
            pool[oc] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < 10; c++) {
            float sum = b_fc[c];
            for (int oc = 0; oc < 8; oc++)
                sum += pool[oc] * w_fc[c * 8 + oc];
            logits[c] = sum;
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