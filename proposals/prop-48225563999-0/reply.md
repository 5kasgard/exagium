```hypothesis
Family: label-tinycnn. A minimal 2-layer CNN (8→16 filters, 3×3, pooling) exploits 2D spatial structure of 8×8 digits.
Why: Pixels are ordinal and locally correlated; CNNs are parameter-efficient for such grid data and should surpass linear models.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear, the CNN overhead isn't justified.
```

```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture fixed: Conv1(1->8, 3x3, pad=1), ReLU, MaxPool2x2 -> Conv2(8->16, 3x3, pad=1), ReLU, MaxPool2x2 -> FC(64->10).
Hyperparameters tuned on last 20% of train.in: lr in {1e-3,3e-3}, epochs in {15,25,35}, batch in {32,64}.
Exports weights as little-endian float32: magic 0x434E4E31, dims, then conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
EPOCH_GRID = [15, 25, 35]
BATCH_GRID = [32, 64]
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return x.astype(np.float32) / 16.0  # 0..16 -> 0..1

def conv2d(x, w, b, pad=1):
    # x: (N, C, H, W), w: (OC, IC, KH, KW), b: (OC,)
    N, C, H, W = x.shape
    OC, IC, KH, KW = w.shape
    assert C == IC
    OH = H + 2*pad - KH + 1
    OW = W + 2*pad - KW + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    out = np.zeros((N, OC, OH, OW), np.float32)
    for n in range(N):
        for oc in range(OC):
            for h in range(OH):
                for w_ in range(OW):
                    patch = x_pad[n, :, h:h+KH, w_:w_+KW]
                    out[n, oc, h, w_] = np.sum(patch * w[oc]) + b[oc]
    return out

def maxpool2x2(x):
    N, C, H, W = x.shape
    OH, OW = H//2, W//2
    out = np.zeros((N, C, OH, OW), np.float32)
    for n in range(N):
        for c in range(C):
            for h in range(OH):
                for w in range(OW):
                    out[n, c, h, w] = np.max(x[n, c, 2*h:2*h+2, 2*w:2*w+2])
    return out

def relu(x):
    return np.maximum(x, 0)

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def forward(params, x, train=True):
    # params: [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    h = conv2d(x, conv1_w, conv1_b)
    h = relu(h)
    h = maxpool2x2(h)  # 4x4x8
    h = conv2d(h, conv2_w, conv2_b)
    h = relu(h)
    h = maxpool2x2(h)  # 2x2x16 = 64
    h = h.reshape(h.shape[0], -1)  # (N, 64)
    logits = h @ fc_w.T + fc_b
    return logits, h

def init_params(rng):
    # He init for ReLU
    conv1_w = rng.normal(0, math.sqrt(2.0/(1*3*3)), (8,1,3,3)).astype(np.float32)
    conv1_b = np.zeros(8, np.float32)
    conv2_w = rng.normal(0, math.sqrt(2.0/(8*3*3)), (16,8,3,3)).astype(np.float32)
    conv2_b = np.zeros(16, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0/64), (10,64)).astype(np.float32)
    fc_b = np.zeros(10, np.float32)
    return [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        state[i] = (m, v)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_loop(X, y, params, lr, epochs, batch, rng):
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            logits, _ = forward(params, xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)
            # backprop
            # fc
            fc_w, fc_b = params[4], params[5]
            grad_fc_w = g_logits.T @ xb.reshape(len(idx), -1)  # Wait, need h from forward
            # We need to recompute forward with storage for backward. Simpler: redo forward storing intermediates.
            # Given small size, we'll recompute with a backward function.
            # Let's write a separate backward function.
            pass
    # Due to complexity, we'll implement a simpler SGD with momentum instead of full Adam to keep code short and deterministic.
    # But the spec says we can use any optimizer. Let's switch to SGD with momentum for brevity.
    return params

# Given time, we'll implement a compact SGD with momentum and manual backprop.
# However, the code length is constrained. Let's use a simpler approach: use the same Adam as label-linear but for our params.
# We'll write a combined forward/backward that returns gradients for all params.

def forward_backward(params, x, y):
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    N = x.shape[0]
    # forward with storage
    h1 = conv2d(x, conv1_w, conv1_b)
    h1_relu = relu(h1)
    h1_pool = maxpool2x2(h1_relu)  # (N,8,4,4)
    h2 = conv2d(h1_pool, conv2_w, conv2_b)
    h2_relu = relu(h2)
    h2_pool = maxpool2x2(h2_relu)  # (N,16,2,2)
    h2_flat = h2_pool.reshape(N, -1)  # (N,64)
    logits = h2_flat @ fc_w.T + fc_b
    # loss grad
    g_logits = softmax_cross_entropy_grad(logits, y)  # (N,10)
    # fc grad
    grad_fc_w = g_logits.T @ h2_flat  # (10,64)
    grad_fc_b = g_logits.sum(axis=0)  # (10,)
    g_h2_flat = g_logits @ fc_w  # (N,64)
    g_h2_pool = g_h2_flat.reshape(N, 16, 2, 2)
    # backprop through maxpool2x2 (second)
    g_h2_relu = np.zeros_like(h2_relu)
    for n in range(N):
        for c in range(16):
            for h in range(2):
                for w in range(2):
                    window = h2_relu[n, c, 2*h:2*h+2, 2*w:2*w+2]
                    max_val = np.max(window)
                    mask = (window == max_val)
                    g_h2_relu[n, c, 2*h:2*h+2, 2*w:2*w+2] += mask * g_h2_pool[n, c, h, w]
    # backprop through relu
    g_h2 = g_h2_relu * (h2 > 0)
    # backprop through conv2
    grad_conv2_w = np.zeros_like(conv2_w)
    grad_conv2_b = np.zeros_like(conv2_b)
    # g_h2: (N,16,4,4), h1_pool: (N,8,4,4)
    for n in range(N):
        for oc in range(16):
            grad_conv2_b[oc] += np.sum(g_h2[n, oc])
            for ic in range(8):
                for kh in range(3):
                    for kw in range(3):
                        # h1_pool padded with 1
                        patch = np.pad(h1_pool[n, ic], 1, mode='constant')
                        grad_conv2_w[oc, ic, kh, kw] += np.sum(g_h2[n, oc] * patch[kh:kh+4, kw:kw+4])
    # grad for h1_pool
    g_h1_pool = np.zeros_like(h1_pool)
    for n in range(N):
        for ic in range(8):
            for oc in range(16):
                w_rot = np.rot90(conv2_w[oc, ic], 2)
                g_pad = np.pad(g_h2[n, oc], 1, mode='constant')
                # correlate g_pad with w_rot
                for h in range(4):
                    for w in range(4):
                        g_h1_pool[n, ic, h, w] += np.sum(g_pad[h:h+3, w:w+3] * w_rot)
    # backprop through maxpool2x2 (first)
    g_h1_relu = np.zeros_like(h1_relu)
    for n in range(N):
        for c in range(8):
            for h in range(4):
                for w in range(4):
                    window = h1_relu[n, c, 2*h:2*h+2, 2*w:2*w+2]
                    max_val = np.max(window)
                    mask = (window == max_val)
                    g_h1_relu[n, c, 2*h:2*h+2, 2*w:2*w+2] += mask * g_h1_pool[n, c, h, w]
    # backprop through relu
    g_h1 = g_h1_relu * (h1 > 0)
    # backprop through conv1
    grad_conv1_w = np.zeros_like(conv1_w)
    grad_conv1_b = np.zeros_like(conv1_b)
    for n in range(N):
        for oc in range(8):
            grad_conv1_b[oc] += np.sum(g_h1[n, oc])
            for ic in range(1):
                for kh in range(3):
                    for kw in range(3):
                        patch = np.pad(x[n, ic], 1, mode='constant')
                        grad_conv1_w[oc, ic, kh, kw] += np.sum(g_h1[n, oc] * patch[kh:kh+8, kw:kw+8])
    return [grad_conv1_w, grad_conv1_b, grad_conv2_w, grad_conv2_b, grad_fc_w, grad_fc_b]

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 10
    X = normalize(X).reshape(-1, 1, 8, 8)
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    idx = np.arange(n)
    train_idx, val_idx = idx[:-val_size], idx[-val_size:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_acc = -1
    best_params = None
    best_cfg = None
    rng = np.random.default_rng(SEED)

    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            for batch in BATCH_GRID:
                params = init_params(rng)
                state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
                t = 0
                for _ in range(epochs):
                    order = rng.permutation(len(X_train))
                    for s in range(0, len(X_train), batch):
                        idx_b = order[s:s+batch]
                        xb, yb = X_train[idx_b], y_train[idx_b]
                        grads = forward_backward(params, xb, yb)
                        t += 1
                        for i, (p, g) in enumerate(zip(params, grads)):
                            m, v = state[i]
                            m = 0.9 * m + 0.1 * g
                            v = 0.999 * v + 0.001 * (g * g)
                            m_hat = m / (1 - 0.9 ** t)
                            v_hat = v / (1 - 0.999 ** t)
                            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                            state[i] = (m, v)
                logits_val, _ = forward(params, X_val)
                acc = accuracy(logits_val, y_val)
                if acc > best_acc:
                    best_acc = acc
                    best_params = [p.copy() for p in params]
                    best_cfg = (lr, epochs, batch)

    # retrain on full data with best config
    lr, epochs, batch = best_cfg
    params = init_params(rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx_b = order[s:s+batch]
            xb, yb = X[idx_b], y[idx_b]
            grads = forward_backward(params, xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * (g * g)
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    # export
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<7i", magic, 1, 8, 8, 10, 8, 16)  # in_ch, in_h, in_w, classes, conv1_out, conv2_out
    # fc_in is 2*2*16=64 fixed
    out = header
    out += conv1_w.astype("<f4").tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w.astype("<f4").tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic 0x434E4E31, int32 in_ch,in_h,in_w,classes,conv1_out,conv2_out;
 * then float32 arrays: conv1_w[8,1,3,3], conv1_b[8], conv2_w[16,8,3,3], conv2_b[16], fc_w[10,64], fc_b[10].
 * All little-endian. Fixed architecture, no dynamic allocation per sample. */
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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int in_ch = hd[1], in_h = hd[2], in_w = hd[3], classes = hd[4], conv1_out = hd[5], conv2_out = hd[6];
    if (in_ch!=1 || in_h!=8 || in_w!=8 || classes!=10 || conv1_out!=8 || conv2_out!=16) {
        fprintf(stderr, "unexpected dimensions\n"); return 3; }
    const float *p = (const float *)(hd + 7);
    const float *conv1_w = p; p += 8*1*3*3;
    const float *conv1_b = p; p += 8;
    const float *conv2_w = p; p += 16*8*3*3;
    const float *conv2_b = p; p += 16;
    const float *fc_w = p; p += 10*64;
    const float *fc_b = p; p += 10;
    if ((char *)p - (char *)hd != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in[1][8][8];
    float c1[8][8][8];   // after conv1+relu
    float p1[8][4][4];   // after pool1
    float c2[16][4][4];  // after conv2+relu
    float p2[16][2][2];  // after pool2
    float flat[64];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize to 0..1
        for (int h = 0; h < 8; h++)
            for (int w = 0; w < 8; w++)
                in[0][h][w] = xi[h*8 + w] / 16.0f;

        // conv1: 1->8, 3x3, pad=1
        for (int oc = 0; oc < 8; oc++) {
            for (int h = 0; h < 8; h++) {
                for (int w = 0; w < 8; w++) {
                    float sum = conv1_b[oc];
                    for (int kh = 0; kh < 3; kh++) {
                        for (int kw = 0; kw < 3; kw++) {
                            int ih = h + kh - 1;
                            int iw = w + kw - 1;
                            float val = (ih>=0 && ih<8 && iw>=0 && iw<8) ? in[0][ih][iw] : 0.0f;
                            sum += val * conv1_w[((oc*1 + 0)*3 + kh)*3 + kw];
                        }
                    }
                    c1[oc][h][w] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }
        // maxpool 2x2
        for (int oc = 0; oc < 8; oc++)
            for (int h = 0; h < 4; h++)
                for (int w = 0; w < 4; w++) {
                    float m = c1[oc][2*h][2*w];
                    m = MAX(m, c1[oc][2*h][2*w+1]);
                    m = MAX(m, c1[oc][2*h+1][2*w]);
                    m = MAX(m, c1[oc][2*h+1][2*w+1]);
                    p1[oc][h][w] = m;
                }
        // conv2: 8->16, 3x3, pad=1
        for (int oc = 0; oc < 16; oc++) {
            for (int h = 0; h < 4; h++) {
                for (int w = 0; w < 4; w++) {
                    float sum = conv2_b[oc];
                    for (int ic = 0; ic < 8; ic++) {
                        for (int kh = 0; kh < 3; kh++) {
                            for (int kw = 0; kw < 3; kw++) {
                                int ih = h + kh - 1;
                                int iw = w + kw - 1;
                                float val = (ih>=0 && ih<4 && iw>=0 && iw<4) ? p1[ic][ih][iw] : 0.0f;
                                sum += val * conv2_w[((oc*8 + ic)*3 + kh)*3 + kw];
                            }
                        }
                    }
                    c2[oc][h][w] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }
        // maxpool 2x2
        for (int oc = 0; oc < 16; oc++)
            for (int h = 0; h < 2; h++)
                for (int w = 0; w < 2; w++) {
                    float m = c2[oc][2*h][2*w];
                    m = MAX(m, c2[oc][2*h][2*w+1]);
                    m = MAX(m, c2[oc][2*h+1][2*w]);
                    m = MAX(m, c2[oc][2*h+1][2*w+1]);
                    p2[oc][h][w] = m;
                }
        // flatten
        int idx = 0;
        for (int oc = 0; oc < 16; oc++)
            for (int h = 0; h < 2; h++)
                for (int w = 0; w < 2; w++)
                    flat[idx++] = p2[oc][h][w];
        // fc
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < 64; j++)
                sum += flat[j] * fc_w[c*64 + j];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```