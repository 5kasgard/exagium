```hypothesis
Family: label-cnn. A tiny CNN with two 3x3 conv layers (8 and 16 channels), ReLU, global average pooling, and a dense layer exploits the 8x8 spatial structure of optdigits. Weight sharing and small dense layer yield higher accuracy than GBDT with lower inference cost (est. <10k instructions/item). Failure: if accuracy ≤0.979 or instructions >20k.
```

```python
import json, struct, sys, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
LR_CANDIDATES = [0.001, 0.003, 0.01]
BATCH = 64
MAX_EPOCHS = 50
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad=1, stride=1):
    N, C, H, W = x.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    windows = sliding_window_view(x_pad, (kh, kw), axis=(2,3))
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    windows = windows[:, :, :OH, :OW].transpose(0,2,3,1,4,5).reshape(N, OH, OW, -1)
    return windows, (OH, OW)

def init_params(rng):
    params = {}
    params['conv1_w'] = rng.normal(0, np.sqrt(2./9), (8,1,3,3)).astype(np.float32)
    params['conv1_b'] = np.zeros(8, np.float32)
    params['conv2_w'] = rng.normal(0, np.sqrt(2./72), (16,8,3,3)).astype(np.float32)
    params['conv2_b'] = np.zeros(16, np.float32)
    params['dense_w'] = rng.normal(0, np.sqrt(2./16), (10,16)).astype(np.float32)
    params['dense_b'] = np.zeros(10, np.float32)
    return params

def forward(params, x, mean, std):
    x = (x.astype(np.float32) - mean) / std
    col1, _ = im2col(x, 3,3, pad=1)
    w1f = params['conv1_w'].reshape(8, -1)
    out1 = (col1 @ w1f.T + params['conv1_b']).transpose(0,3,1,2)
    relu1 = np.maximum(out1, 0)
    col2, _ = im2col(relu1, 3,3, pad=1)
    w2f = params['conv2_w'].reshape(16, -1)
    out2 = (col2 @ w2f.T + params['conv2_b']).transpose(0,3,1,2)
    relu2 = np.maximum(out2, 0)
    gap = relu2.mean(axis=(2,3))
    logits = gap @ params['dense_w'].T + params['dense_b']
    return logits, (x, relu1, relu2, gap, col1, col2)

def loss_and_grad(params, cache, y):
    x, relu1, relu2, gap, col1, col2 = cache
    N = x.shape[0]
    # softmax cross-entropy
    logits = gap @ params['dense_w'].T + params['dense_b']
    max_log = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    # dense grads
    grad_dense_w = probs.T @ gap + 2*L2*params['dense_w']
    grad_dense_b = probs.sum(axis=0)
    dgap = probs @ params['dense_w']
    # gap grad: dgap (N,16) -> drelu2 (N,16,8,8)
    drelu2 = dgap[:, :, None, None] / 64.0  # 8*8=64
    # relu2 grad
    dout2 = drelu2 * (relu2 > 0)
    # conv2 grad
    dout2_t = dout2.transpose(0,2,3,1).reshape(N, 64, 16)
    grad_conv2_w = dout2_t.transpose(0,2,1).reshape(16, N*64) @ col2.reshape(N*64, -1) / N + 2*L2*params['conv2_w']
    grad_conv2_b = dout2.sum(axis=(0,2,3))
    # col2 grad
    dcol2 = dout2_t @ params['conv2_w'].reshape(16, -1)
    drelu1 = dcol2.reshape(N, 8, 8, -1).transpose(0,3,1,2)
    # relu1 grad
    dout1 = drelu1 * (relu1 > 0)
    # conv1 grad
    dout1_t = dout1.transpose(0,2,3,1).reshape(N, 64, 8)
    grad_conv1_w = dout1_t.transpose(0,2,1).reshape(8, N*64) @ col1.reshape(N*64, -1) / N + 2*L2*params['conv1_w']
    grad_conv1_b = dout1.sum(axis=(0,2,3))
    grads = {
        'conv1_w': grad_conv1_w.astype(np.float32),
        'conv1_b': grad_conv1_b.astype(np.float32),
        'conv2_w': grad_conv2_w.astype(np.float32),
        'conv2_b': grad_conv2_b.astype(np.float32),
        'dense_w': grad_dense_w.astype(np.float32),
        'dense_b': grad_dense_b.astype(np.float32),
    }
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    return loss, grads

def adam_update(params, grads, state, t, lr):
    for k in params:
        m, v = state[k]
        g = grads[k]
        m *= BETA1; m += (1-BETA1)*g
        v *= BETA2; v += (1-BETA2)*g*g
        m_hat = m / (1 - BETA1**t)
        v_hat = v / (1 - BETA2**t)
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + EPS)

def train_epoch(params, state, X, y, mean, std, lr, t, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(params, xb, mean, std)
        loss, grads = loss_and_grad(params, cache, yb)
        total_loss += loss * len(yb)
        t += 1
        adam_update(params, grads, state, t, lr)
    return total_loss / n, t

def evaluate(params, X, y, mean, std):
    logits, _ = forward(params, X, mean, std)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # reshape to (N,1,8,8)
    X = X.reshape(-1, 1, 8, 8)
    n = X.shape[0]
    split = int(0.8 * n)
    # tuning split: last 20% in file order
    train_X, train_y = X[:split], y[:split]
    val_X, val_y = X[split:], y[split:]
    # normalize using train split
    mean = train_X.mean(axis=0, keepdims=True).astype(np.float32)
    std = train_X.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    train_X = (train_X.astype(np.float32) - mean) / std
    val_X = (val_X.astype(np.float32) - mean) / std

    rng = np.random.default_rng(SEED)
    best_lr = LR_CANDIDATES[0]
    best_acc = 0.0
    best_epoch = 0
    for lr in LR_CANDIDATES:
        params = init_params(rng)
        state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
        t = 0
        for epoch in range(MAX_EPOCHS):
            _, t = train_epoch(params, state, train_X, train_y, mean, std, lr, t, rng)
            acc = evaluate(params, val_X, val_y, mean, std)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epoch = epoch + 1
        # reset for next lr (not strictly needed as we re-init)
    # retrain on full data with best_lr for best_epoch epochs
    full_mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    full_std = X.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    X_full = (X.astype(np.float32) - full_mean) / full_std
    params = init_params(rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    for epoch in range(best_epoch):
        _, t = train_epoch(params, state, X_full, y, full_mean, full_std, best_lr, t, rng)

    # export weights
    # header: magic, input_bytes, conv1_out, conv2_out, num_classes
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5I", magic, 64, 8, 16, C)
    # data: mean[64], std[64], conv1_w[8*1*3*3], conv1_b[8], conv2_w[16*8*3*3], conv2_b[16], dense_w[10*16], dense_b[10]
    mean_flat = full_mean.reshape(64).astype('<f4')
    std_flat = full_std.reshape(64).astype('<f4')
    conv1_w = params['conv1_w'].reshape(-1).astype('<f4')
    conv1_b = params['conv1_b'].astype('<f4')
    conv2_w = params['conv2_w'].reshape(-1).astype('<f4')
    conv2_b = params['conv2_b'].astype('<f4')
    dense_w = params['dense_w'].reshape(-1).astype('<f4')
    dense_b = params['dense_b'].astype('<f4')
    out = header + mean_flat.tobytes() + std_flat.tobytes() + \
          conv1_w.tobytes() + conv1_b.tobytes() + \
          conv2_w.tobytes() + conv2_b.tobytes() + \
          dense_w.tobytes() + dense_b.tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int input_bytes = hd[1], conv1_out = hd[2], conv2_out = hd[3], C = hd[4];
    if (input_bytes != 64 || conv1_out != 8 || conv2_out != 16 || C != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    float *ptr = (float*)(hd + 5);
    float *mean = ptr; ptr += 64;
    float *std = ptr; ptr += 64;
    float *conv1_w = ptr; ptr += 8*1*3*3;
    float *conv1_b = ptr; ptr += 8;
    float *conv2_w = ptr; ptr += 16*8*3*3;
    float *conv2_b = ptr; ptr += 16;
    float *dense_w = ptr; ptr += 10*16;
    float *dense_b = ptr; ptr += 10;
    if ((unsigned char*)ptr != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in[64], tmp1[8][8][8], tmp2[16][8][8], gap[16], logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) in[j] = (xi[j] - mean[j]) / std[j];

        // conv1: 8 filters, 3x3, pad=1, stride=1 on 1x8x8 -> 8x8x8
        for (int oc = 0; oc < 8; oc++) {
            for (int h = 0; h < 8; h++) {
                for (int w = 0; w < 8; w++) {
                    float sum = conv1_b[oc];
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = h + kh - 1;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = w + kw - 1;
                            if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                                float val = in[ih*8 + iw];
                                sum += val * conv1_w[((oc*1 + 0)*3 + kh)*3 + kw];
                            }
                        }
                    }
                    tmp1[oc][h][w] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // conv2: 16 filters, 3x3, pad=1 on 8x8x8 -> 16x8x8
        for (int oc = 0; oc < 16; oc++) {
            for (int h = 0; h < 8; h++) {
                for (int w = 0; w < 8; w++) {
                    float sum = conv2_b[oc];
                    for (int ic = 0; ic < 8; ic++) {
                        for (int kh = 0; kh < 3; kh++) {
                            int ih = h + kh - 1;
                            for (int kw = 0; kw < 3; kw++) {
                                int iw = w + kw - 1;
                                if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                                    float val = tmp1[ic][ih][iw];
                                    sum += val * conv2_w[((oc*8 + ic)*3 + kh)*3 + kw];
                                }
                            }
                        }
                    }
                    tmp2[oc][h][w] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // global average pool
        for (int oc = 0; oc < 16; oc++) {
            float sum = 0;
            for (int h = 0; h < 8; h++)
                for (int w = 0; w < 8; w++)
                    sum += tmp2[oc][h][w];
            gap[oc] = sum / 64.0f;
        }

        // dense
        for (int c = 0; c < 10; c++) {
            float sum = dense_b[c];
            for (int oc = 0; oc < 16; oc++)
                sum += gap[oc] * dense_w[c*16 + oc];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```