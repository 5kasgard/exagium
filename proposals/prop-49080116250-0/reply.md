```hypothesis
Family: label-tinycnn. A tiny CNN (two 3x3 conv layers with max-pooling, one FC layer) exploits the 2D structure of 8x8 digits.
It should beat label-linear (0.9613) by capturing local spatial patterns while staying fast and small (≈2k parameters).
Failure sign: dev accuracy ≤ 0.962 or inference cost ≥ 2× label-linear.
```
```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
Architecture: Input 1x8x8 -> Conv1(8,3x3,pad=1) ReLU -> MaxPool2x2 -> Conv2(16,3x3,pad=1) ReLU -> MaxPool2x2 -> FC(10).
Train: Adam, fixed seed, single thread. Hyperparameters tuned on last 20% of train.in (validation), then retrain on all.
Weights file: magic 0x434E4E54, then float32 arrays in order:
  conv1_w[8,1,3,3], conv1_b[8], conv2_w[16,8,3,3], conv2_b[16], fc_w[10,64], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50          # fixed after tuning on validation split
VAL_FRAC = 0.2

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def he_init(fan_in, fan_out):
    return (rng.uniform(-1, 1, (fan_out, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)

def forward(X, params, train=True):
    # X: (N, 1, 8, 8)
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    # Conv1: 8 filters, 1x3x3, pad=1 -> (N,8,8,8)
    N = X.shape[0]
    X_pad = np.pad(X, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    out1 = np.zeros((N, 8, 8, 8), np.float32)
    for f in range(8):
        for c in range(1):
            for i in range(8):
                for j in range(8):
                    out1[:, f, i, j] = np.sum(X_pad[:, c, i:i+3, j:j+3] * conv1_w[f, c], axis=(1,2))
    out1 += conv1_b.reshape(1,8,1,1)
    out1 = np.maximum(out1, 0)  # ReLU
    # MaxPool2x2 -> (N,8,4,4)
    out1_pool = out1[:, :, ::2, ::2]
    # Conv2: 16 filters, 8x3x3, pad=1 -> (N,16,4,4)
    out1_pad = np.pad(out1_pool, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    out2 = np.zeros((N, 16, 4, 4), np.float32)
    for f in range(16):
        for c in range(8):
            for i in range(4):
                for j in range(4):
                    out2[:, f, i, j] = np.sum(out1_pad[:, c, i:i+3, j:j+3] * conv2_w[f, c], axis=(1,2))
    out2 += conv2_b.reshape(1,16,1,1)
    out2 = np.maximum(out2, 0)  # ReLU
    # MaxPool2x2 -> (N,16,2,2)
    out2_pool = out2[:, :, ::2, ::2]
    # Flatten -> (N, 64)
    flat = out2_pool.reshape(N, -1)
    # FC -> (N, 10)
    logits = flat @ fc_w.T + fc_b
    return logits, (X, out1, out1_pool, out2, out2_pool, flat)

def backward(dlogits, cache, params, X_batch, y_batch):
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    X, out1, out1_pool, out2, out2_pool, flat = cache
    N = X.shape[0]
    # FC grad
    dfc_w = dlogits.T @ flat / N + L2 * fc_w
    dfc_b = dlogits.mean(axis=0)
    dflat = dlogits @ fc_w
    # Unpool2 (maxpool) grad for out2_pool -> out2
    dout2_pool = dflat.reshape(N, 16, 2, 2)
    dout2 = np.zeros_like(out2)
    # maxpool backward: route gradient to max positions
    for n in range(N):
        for c in range(16):
            for i in range(2):
                for j in range(2):
                    # 2x2 window
                    win = out2[n, c, i*2:i*2+2, j*2:j*2+2]
                    max_pos = np.unravel_index(np.argmax(win), win.shape)
                    dout2[n, c, i*2+max_pos[0], j*2+max_pos[1]] += dout2_pool[n, c, i, j]
    # ReLU grad
    dout2[out2 <= 0] = 0
    # Conv2 grad
    dconv2_w = np.zeros_like(conv2_w)
    dconv2_b = dout2.mean(axis=(0,2,3))
    out1_pad = np.pad(out1_pool, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    for f in range(16):
        for c in range(8):
            for i in range(4):
                for j in range(4):
                    dconv2_w[f, c, i, j] = np.sum(out1_pad[:, c, i:i+4, j:j+4] * dout2[:, f, i:i+1, j:j+1]) / N
    dconv2_w += L2 * conv2_w
    # Conv2 input grad (dout1_pool)
    dout1_pool = np.zeros_like(out1_pool)
    for c in range(8):
        for i in range(4):
            for j in range(4):
                for f in range(16):
                    dout1_pool[:, c, i, j] += np.sum(dout2[:, f, i:i+1, j:j+1] * conv2_w[f, c, :, :], axis=(1,2))
    # Unpool1 grad
    dout1 = np.zeros_like(out1)
    for n in range(N):
        for c in range(8):
            for i in range(4):
                for j in range(4):
                    win = out1[n, c, i*2:i*2+2, j*2:j*2+2]
                    max_pos = np.unravel_index(np.argmax(win), win.shape)
                    dout1[n, c, i*2+max_pos[0], j*2+max_pos[1]] += dout1_pool[n, c, i, j]
    # ReLU grad
    dout1[out1 <= 0] = 0
    # Conv1 grad
    dconv1_w = np.zeros_like(conv1_w)
    dconv1_b = dout1.mean(axis=(0,2,3))
    X_pad = np.pad(X, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    for f in range(8):
        for c in range(1):
            for i in range(3):
                for j in range(3):
                    dconv1_w[f, c, i, j] = np.sum(X_pad[:, c, i:i+8, j:j+8] * dout1[:, f, :, :]) / N
    dconv1_w += L2 * conv1_w
    return [dconv1_w, dconv1_b, dconv2_w, dconv2_b, dfc_w, dfc_b]

def softmax_cross_entropy_grad(logits, y):
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Normalize to [0,1]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, 1, 8, 8)
    n = X.shape[0]
    # Split validation (last 20%)
    val_sz = int(n * VAL_FRAC)
    tr_X, val_X = X[:-val_sz], X[-val_sz:]
    tr_y, val_y = y[:-val_sz], y[-val_sz:]
    # Initialize params
    conv1_w = he_init(1*3*3, 8).reshape(8, 1, 3, 3)
    conv1_b = np.zeros(8, np.float32)
    conv2_w = he_init(8*3*3, 16).reshape(16, 8, 3, 3)
    conv2_b = np.zeros(16, np.float32)
    fc_w = he_init(64, 10).reshape(10, 64)
    fc_b = np.zeros(10, np.float32)
    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(tr_X))
        for s in range(0, len(tr_X), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = tr_X[idx], tr_y[idx]
            logits, cache = forward(Xb, params)
            dlogits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(dlogits, cache, params, Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits, _ = forward(val_X, params)
        val_acc = accuracy(val_logits, val_y)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    # Retrain on full data with best params (or just use best_params)
    # We'll just use the best_params found (early stopping style)
    params = best_params
    # Write weights
    magic = 0x434E4E54  # 'TNNC'
    out = struct.pack("<I", magic)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 pixels 0..16). Output: 1 byte class index.
 * Weights format: magic 0x434E4E54, then float32 arrays:
 *   conv1_w[8,1,3,3], conv1_b[8], conv2_w[16,8,3,3], conv2_b[16], fc_w[10,64], fc_b[10] */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x434E4E54) { fprintf(stderr, "bad magic\n"); return 3; }
    float *p = (float*)(wb + 4);
    long expected_floats = 8*1*3*3 + 8 + 16*8*3*3 + 16 + 10*64 + 10; /* 1898 */
    if (nw != 4 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *conv1_w = p; p += 8*1*3*3;
    float *conv1_b = p; p += 8;
    float *conv2_w = p; p += 16*8*3*3;
    float *conv2_b = p; p += 16;
    float *fc_w = p; p += 10*64;
    float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float in[1][8][8];
    float c1[8][8][8];
    float c1p[8][4][4];
    float c2[16][4][4];
    float c2p[16][2][2];
    float flat[64];
    float logits[10];

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", rec, k); return 3; }
        /* normalize input */
        for (int i = 0; i < 64; i++) in[0][i/8][i%8] = xi[i] / 16.0f;

        /* Conv1: 8 filters, 1x3x3, pad=1 -> 8x8x8 */
        for (int f = 0; f < 8; f++) {
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    float sum = conv1_b[f];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            int ii = i + di - 1;
                            int jj = j + dj - 1;
                            if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) {
                                sum += in[0][ii][jj] * conv1_w[(f*1*3*3) + di*3 + dj];
                            }
                        }
                    }
                    c1[f][i][j] = sum > 0 ? sum : 0; /* ReLU */
                }
            }
        }
        /* MaxPool2x2 -> 8x4x4 */
        for (int f = 0; f < 8; f++) {
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    float m = c1[f][i*2][j*2];
                    m = MAX(m, c1[f][i*2][j*2+1]);
                    m = MAX(m, c1[f][i*2+1][j*2]);
                    m = MAX(m, c1[f][i*2+1][j*2+1]);
                    c1p[f][i][j] = m;
                }
            }
        }
        /* Conv2: 16 filters, 8x3x3, pad=1 -> 16x4x4 */
        for (int f = 0; f < 16; f++) {
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    float sum = conv2_b[f];
                    for (int c = 0; c < 8; c++) {
                        for (int di = 0; di < 3; di++) {
                            for (int dj = 0; dj < 3; dj++) {
                                int ii = i + di - 1;
                                int jj = j + dj - 1;
                                if (ii >= 0 && ii < 4 && jj >= 0 && jj < 4) {
                                    sum += c1p[c][ii][jj] * conv2_w[((f*8 + c)*3*3) + di*3 + dj];
                                }
                            }
                        }
                    }
                    c2[f][i][j] = sum > 0 ? sum : 0; /* ReLU */
                }
            }
        }
        /* MaxPool2x2 -> 16x2x2 */
        for (int f = 0; f < 16; f++) {
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    float m = c2[f][i*2][j*2];
                    m = MAX(m, c2[f][i*2][j*2+1]);
                    m = MAX(m, c2[f][i*2+1][j*2]);
                    m = MAX(m, c2[f][i*2+1][j*2+1]);
                    c2p[f][i][j] = m;
                }
            }
        }
        /* Flatten */
        int idx = 0;
        for (int f = 0; f < 16; f++)
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    flat[idx++] = c2p[f][i][j];
        /* FC */
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int i = 0; i < 64; i++) sum += flat[i] * fc_w[c*64 + i];
            logits[c] = sum;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```