```hypothesis
The anomaly windows contain localized temporal patterns (spikes, level shifts, frequency changes) that per-byte independent features cannot capture well. A tiny 1D temporal convolutional network (16 filters, kernel 5, global average pooling, linear) learns local detectors for these patterns. With ~130 parameters it should exceed label-linear accuracy on dev by >0.5% absolute while adding only ~5k multiply-adds per item. If dev accuracy does not beat label-linear by at least 0.5%, the family does not justify its complexity.
```
```python
"""label-tcn1d: tiny 1D temporal conv net for fixed-byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses last 20% of train.in (file order) as tuning split
to pick epoch count, then retrains on all train data."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
FILTERS = 16
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2 to keep length 64

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_forward(x, W, b):  # x: (N, L), W: (F, 1, K), b: (F,)
    N, L = x.shape
    F, _, K = W.shape
    pad = PADDING
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, F, L), dtype=np.float32)
    for f in range(F):
        for i in range(L):
            out[:, f, i] = np.dot(x_pad[:, i:i+K], W[f, 0]) + b[f]
    return out

def conv1d_backward(x, grad_out, W):  # returns grad_x, grad_W, grad_b
    N, L = x.shape
    F, _, K = W.shape
    pad = PADDING
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    grad_x = np.zeros_like(x)
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, dtype=np.float32)
    for f in range(F):
        grad_b[f] = grad_out[:, f, :].sum()
        for i in range(L):
            grad_W[f, 0] += np.dot(grad_out[:, f, i], x_pad[:, i:i+K])
            grad_x[:, i:i+K] += grad_out[:, f, i:i+1] * W[f, 0]
    return grad_x, grad_W, grad_b

def relu_forward(x):
    return np.maximum(x, 0)

def relu_backward(x, grad):
    return grad * (x > 0)

def avgpool_forward(x):  # x: (N, F, L) -> (N, F)
    return x.mean(axis=2)

def avgpool_backward(grad, L):  # grad: (N, F) -> (N, F, L)
    return grad[:, :, None] / L

def linear_forward(x, W, b):  # x: (N, F), W: (F, C), b: (C,)
    return x @ W + b

def linear_backward(x, grad):  # returns grad_x, grad_W, grad_b
    grad_W = x.T @ grad
    grad_b = grad.sum(axis=0)
    grad_x = grad @ W.T
    return grad_x, grad_W, grad_b

def softmax_crossentropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def init_params(F, K, C):
    # He init for conv
    W_conv = rng.normal(0, np.sqrt(2.0 / K), size=(F, 1, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Xavier for linear
    W_lin = rng.normal(0, np.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    return [W_conv, b_conv, W_lin, b_lin]

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def forward(X, params):
    Wc, bc, Wl, bl = params
    h = conv1d_forward(X, Wc, bc)
    h = relu_forward(h)
    h = avgpool_forward(h)
    logits = linear_forward(h, Wl, bl)
    return logits, (h, h, X)  # cache for backward (pool_out, relu_out, conv_in)

def backward(X, y, params, cache):
    Wc, bc, Wl, bl = params
    pool_out, relu_out, conv_in = cache
    logits = linear_forward(pool_out, Wl, bl)
    loss, grad = softmax_crossentropy(logits, y)
    grad_h, grad_Wl, grad_bl = linear_backward(pool_out, grad)
    grad_h = avgpool_backward(grad_h, conv_in.shape[1])  # L=64
    grad_h = relu_backward(relu_out, grad_h)
    grad_X, grad_Wc, grad_bc = conv1d_backward(conv_in, grad_h, Wc)
    return loss, [grad_Wc, grad_bc, grad_Wl, grad_bl]

def train_epoch(X, y, params, state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(xb, params)
        loss, grads = backward(xb, yb, params, cache)
        total_loss += loss * len(yb)
        t += 1
        adam_step(params, grads, state, t, LR)
    return total_loss / n, t

def evaluate(X, y, params):
    logits, _ = forward(X, params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n_all = len(X_all)
    # tuning split: last 20% by file order
    split = int(0.8 * n_all)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]
    # compute normalization stats on training split only
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    X_tr_n = normalize(X_tr.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)
    # init
    params = init_params(FILTERS, KERNEL, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(1, MAX_EPOCHS + 1):
        loss, t = train_epoch(X_tr_n, y_tr, params, state, t)
        acc = evaluate(X_val_n, y_val, params)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {loss:.4f} val_acc {acc:.4f}", file=sys.stderr)
    print(f"best epoch {best_epoch} val_acc {best_acc:.4f}", file=sys.stderr)
    # retrain on all data with best_epoch epochs
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    X_all_n = normalize(X_all.astype(np.float32), mean_all, std_all)
    params = init_params(FILTERS, KERNEL, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        loss, t = train_epoch(X_all_n, y_all, params, state, t)
    # pack weights
    Wc, bc, Wl, bl = params
    # magic 0x54434E31 ('TCN1')
    # layout: magic, d, FILTERS, KERNEL, C, mean[d], std[d], Wc[FILTERS*KERNEL], bc[FILTERS], Wl[FILTERS*C], bl[C]
    header = struct.pack("<5i", 0x54434E31, d, FILTERS, KERNEL, C)
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes()
    body += Wc.reshape(-1).astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    body += Wl.reshape(-1).astype("<f4").tobytes() + bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *Wc = std + d;                    // [F, K]
    float *bc = Wc + F * K;                 // [F]
    float *Wl = bc + F;                     // [F, C]
    float *bl = Wl + F * C;                 // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)F * d * sizeof(float));
    float *pool_out = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    float *x_norm = malloc((size_t)d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        // conv1d with padding 2, stride 1
        for (int f = 0; f < F; f++) {
            const float *w = Wc + f * K;
            float b = bc[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;  // padding=2
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * w[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;  // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pool_out[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * Wl[f * C + c];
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