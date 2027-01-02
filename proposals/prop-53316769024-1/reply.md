```hypothesis
Family: label-tinycnn (tiny convolutional network). The 8x8 digit images have local stroke patterns that convolutions capture better than fully-connected layers. A single 3x3 conv layer with 16 channels, global average pooling, and a linear head has ~330 parameters — far fewer than mlp2l — so inference should be very fast. If dev accuracy is below 0.979 (label-gbdt) or instructions/item exceed 10k, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
CONV_C = 16          # output channels
KERNEL = 3           # 3x3
BATCH = 64
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-3]
EPOCHS_SEARCH = 30
EPOCHS_FULL = 50
VALID_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw):        # x: (N,1,H,W) -> (N*H_out*W_out, kh*kw)
    N, _, H, W = x.shape
    H_out, W_out = H - kh + 1, W - kw + 1
    strides = x.strides
    shape = (N, 1, H_out, W_out, kh, kw)
    strides = (strides[0], strides[1], strides[2]*strides[2], strides[3]*strides[3], strides[2], strides[3])
    # The above is wrong; let's use a safe loop for clarity (tiny sizes).
    cols = np.zeros((N, H_out*W_out, kh*kw), dtype=np.float32)
    for i in range(H_out):
        for j in range(W_out):
            patch = x[:, :, i:i+kh, j:j+kw].reshape(N, -1)
            cols[:, i*W_out+j, :] = patch
    return cols.reshape(-1, kh*kw), H_out, W_out

def forward(x, W_conv, b_conv, W_fc, b_fc):   # x: (N,64)
    N = x.shape[0]
    x = x.reshape(N, 1, 8, 8)
    cols, H_out, W_out = im2col(x, KERNEL, KERNEL)          # (N*H_out*W_out, 9)
    conv = cols @ W_conv.T + b_conv                         # (N*H_out*W_out, CONV_C)
    conv = np.maximum(conv, 0)                              # ReLU
    conv = conv.reshape(N, H_out*W_out, CONV_C).mean(axis=1)  # global avg pool -> (N, CONV_C)
    logits = conv @ W_fc.T + b_fc                           # (N, 10)
    return logits, conv

def loss_grad(logits, y):
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def train_step(x, y, W_conv, b_conv, W_fc, b_fc, lr, l2, opt_state):
    logits, conv = forward(x, W_conv, b_conv, W_fc, b_fc)
    g = loss_grad(logits, y)                        # (N,10)
    # FC gradients
    grad_W_fc = g.T @ conv + l2 * W_fc
    grad_b_fc = g.sum(axis=0)
    # Backprop to conv output (after pooling)
    g_conv = g @ W_fc                               # (N, CONV_C)
    N, H_out, W_out = x.shape[0], 6, 6
    g_conv = g_conv[:, None, :] / (H_out*W_out)     # (N,1,CONV_C) broadcast to (N,36,CONV_C)
    # ReLU mask
    cols, _, _ = im2col(x.reshape(N,1,8,8), KERNEL, KERNEL)
    conv_pre = cols @ W_conv.T + b_conv             # (N*36, CONV_C)
    relu_mask = (conv_pre > 0).reshape(N, 36, CONV_C)
    g_conv = g_conv * relu_mask                     # (N,36,CONV_C)
    # Conv gradients
    g_conv_flat = g_conv.reshape(-1, CONV_C)        # (N*36, CONV_C)
    grad_W_conv = g_conv_flat.T @ cols + l2 * W_conv
    grad_b_conv = g_conv_flat.sum(axis=0)
    # Adam update
    params = [W_conv, b_conv, W_fc, b_fc]
    grads  = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v, t = opt_state[i]
        t += 1
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        opt_state[i] = (m, v, t)
    return -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits[np.arange(N), y] - logits.max(axis=1))).mean()

def evaluate(x, y, W_conv, b_conv, W_fc, b_fc):
    logits, _ = forward(x, W_conv, b_conv, W_fc, b_fc)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = int(n * (1 - VALID_FRAC))
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    # validation is last 20% in file order (no shuffle for split)
    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]

    # per-pixel standardization on train
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_train = ((X_train - mu) / sd).astype(np.float32)
    X_valid = ((X_valid - mu) / sd).astype(np.float32)

    best_acc, best_hp, best_params = -1, None, None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            # init
            W_conv = (rng.uniform(-1,1,(CONV_C, KERNEL*KERNEL)) * math.sqrt(6.0/(KERNEL*KERNEL))).astype(np.float32)
            b_conv = np.zeros(CONV_C, np.float32)
            W_fc   = (rng.uniform(-1,1,(C, CONV_C)) * math.sqrt(6.0/CONV_C)).astype(np.float32)
            b_fc   = np.zeros(C, np.float32)
            opt_state = [(np.zeros_like(p), np.zeros_like(p), 0) for p in (W_conv, b_conv, W_fc, b_fc)]
            for epoch in range(EPOCHS_SEARCH):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    batch_idx = order[s:s+BATCH]
                    train_step(X_train[batch_idx], y_train[batch_idx], W_conv, b_conv, W_fc, b_fc, lr, l2, opt_state)
            acc = evaluate(X_valid, y_valid, W_conv, b_conv, W_fc, b_fc)
            if acc > best_acc:
                best_acc, best_hp = acc, (lr, l2)
                best_params = (W_conv.copy(), b_conv.copy(), W_fc.copy(), b_fc.copy())

    # retrain on full data with best hp
    X_all = ((X - mu) / sd).astype(np.float32)
    W_conv, b_conv, W_fc, b_fc = best_params
    opt_state = [(np.zeros_like(p), np.zeros_like(p), 0) for p in (W_conv, b_conv, W_fc, b_fc)]
    lr, l2 = best_hp
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(len(X_all))
        for s in range(0, len(X_all), BATCH):
            batch_idx = order[s:s+BATCH]
            train_step(X_all[batch_idx], y_all[batch_idx], W_conv, b_conv, W_fc, b_fc, lr, l2, opt_state)

    # write weights: magic, d, C, CONV_C, KERNEL, mu[64], sd[64], W_conv[CONV_C,9], b_conv[CONV_C], W_fc[C,CONV_C], b_fc[C]
    magic = 0x434E4E31  # 'CNN1'
    d = card["input"]["bytes"]
    out = struct.pack("<5i", magic, d, C, CONV_C, KERNEL)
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], CONV_C = hd[3], KERNEL = hd[4];
    if (d != 64 || C != 10 || CONV_C != 16 || KERNEL != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L*(64 + 64 + CONV_C*9 + CONV_C + C*CONV_C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += 64;
    const float *sd = p; p += 64;
    const float *W_conv = p; p += CONV_C * 9;
    const float *b_conv = p; p += CONV_C;
    const float *W_fc = p; p += C * CONV_C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[16][6][6];   // CONV_C x H_out x W_out
    float pooled[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // standardize and reshape to 8x8
        float img[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                img[r][c] = (xi[r*8+c] - mu[r*8+c]) / sd[r*8+c];

        // convolution: 16 filters, 3x3, stride 1, no padding -> 6x6
        for (int f = 0; f < CONV_C; f++) {
            for (int r = 0; r < 6; r++) {
                for (int c = 0; c < 6; c++) {
                    float sum = b_conv[f];
                    for (int kr = 0; kr < 3; kr++)
                        for (int kc = 0; kc < 3; kc++)
                            sum += img[r+kr][c+kc] * W_conv[f*9 + kr*3 + kc];
                    conv_out[f][r][c] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // global average pooling
        for (int f = 0; f < CONV_C; f++) {
            float sum = 0;
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                    sum += conv_out[f][r][c];
            pooled[f] = sum / 36.0f;
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < CONV_C; f++)
                sum += pooled[f] * W_fc[c*CONV_C + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```