```hypothesis
Family: label-conv1d – a tiny 1D convolutional network with global average pooling.
Why: The signal is a noisy sinusoid; anomalies (spike, level shift, frequency change) have local or global temporal signatures that a per-position linear model ignores. Convolution shares weights across time, captures translation-invariant patterns, and with only ~100 parameters it trains in seconds and runs in microseconds.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% or if inference cost (instructions/item) is more than 2× label-linear, the hypothesis is wrong.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64x1 -> Conv1D(F filters, kernel K, padding='same') -> ReLU -> GlobalAvgPool -> Linear(2).
Hyperparameters (F, K) chosen on last 20% of train.in (tuning split), then retrained on all train.
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 200
LR = 1e-3
L2 = 1e-5
PATIENCE = 10

# Hyperparameter grid for tuning split
GRID = [(8, 3), (8, 5), (8, 7), (16, 3), (16, 5), (16, 7)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Conv1D:
    def __init__(self, in_ch, out_ch, k, rng):
        self.K = k
        self.W = (rng.uniform(-1, 1, (out_ch, in_ch, k)) * math.sqrt(6.0 / (in_ch * k))).astype(np.float32)
        self.b = np.zeros(out_ch, np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self.x = None  # cache for backward

    def forward(self, x):  # x: (N, L, C_in)
        N, L, C_in = x.shape
        pad = self.K // 2
        xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
        self.x = xp
        out = np.zeros((N, L, self.W.shape[0]), np.float32)
        for f in range(self.W.shape[0]):
            for c in range(C_in):
                w = self.W[f, c]
                for i in range(L):
                    out[:, i, f] += np.dot(xp[:, i:i+self.K, c], w)
        out += self.b
        self.pre_relu = out.copy()
        np.maximum(out, 0, out=out)
        return out  # (N, L, F)

    def backward(self, grad_out):  # grad_out: (N, L, F)
        N, L, F = grad_out.shape
        grad_out = grad_out * (self.pre_relu > 0)
        self.dW.fill(0); self.db.fill(0)
        pad = self.K // 2
        grad_in = np.zeros_like(self.x)
        for f in range(F):
            self.db[f] = grad_out[:, :, f].sum()
            for c in range(self.W.shape[1]):
                w = self.W[f, c]
                for i in range(L):
                    g = grad_out[:, i, f]
                    self.dW[f, c] += np.dot(self.x[:, i:i+self.K, c].T, g) / N
                    grad_in[:, i:i+self.K, c] += np.outer(g, w)
        # remove padding
        return grad_in[:, pad:-pad, :] if pad > 0 else grad_in

    def update(self, lr, l2, t):
        for param, grad, m, v in [(self.W, self.dW, self.mW, self.vW),
                                  (self.b, self.db, self.mb, self.vb)]:
            grad = grad + l2 * param
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

class Linear:
    def __init__(self, in_dim, out_dim, rng):
        self.W = (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        self.b = np.zeros(out_dim, np.float32)
        self.dW = np.zeros_like(self.W); self.db = np.zeros_like(self.b)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad_out):
        self.dW = self.x.T @ grad_out / grad_out.shape[0]
        self.db = grad_out.mean(axis=0)
        return grad_out @ self.W.T

    def update(self, lr, l2, t):
        for param, grad, m, v in [(self.W, self.dW, self.mW, self.vW),
                                  (self.b, self.db, self.mb, self.vb)]:
            grad = grad + l2 * param
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad

def evaluate(model_conv, model_lin, X, y, mean, std):
    Xn = (X.astype(np.float32) - mean) / std
    Xn = Xn[:, :, None]  # (N, L, 1)
    h = model_conv.forward(Xn)
    h = h.mean(axis=1)  # global avg pool
    logits = model_lin.forward(h)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_one_config(Xtr, ytr, Xval, yval, F, K, rng):
    n, L = Xtr.shape
    mean = Xtr.mean().astype(np.float32)
    std = Xtr.std().astype(np.float32) or 1.0
    Xtr_n = (Xtr.astype(np.float32) - mean) / std
    Xval_n = (Xval.astype(np.float32) - mean) / std
    Xtr_n = Xtr_n[:, :, None]
    Xval_n = Xval_n[:, :, None]

    conv = Conv1D(1, F, K, rng)
    lin = Linear(F, 2, rng)

    best_val = 0.0
    best_params = None
    wait = 0
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr_n[idx], ytr[idx]
            h = conv.forward(xb)
            h = h.mean(axis=1)
            logits = lin.forward(h)
            loss, grad = softmax_cross_entropy(logits, yb)
            grad = lin.backward(grad)
            grad = conv.backward(grad[:, None, :])  # (B, L, F)
            t += 1
            conv.update(LR, L2, t)
            lin.update(LR, L2, t)
        val_acc = evaluate(conv, lin, Xval, yval, mean, std)
        if val_acc > best_val:
            best_val = val_acc
            best_params = (conv.W.copy(), conv.b.copy(), lin.W.copy(), lin.b.copy(), mean, std)
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    # restore best
    conv.W, conv.b, lin.W, lin.b, mean, std = best_params
    return conv, lin, mean, std, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    Xtr, ytr = X[:split], y[:split]
    Xval, yval = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_model = None
    for F, K in GRID:
        conv, lin, mean, std, val_acc = train_one_config(Xtr, ytr, Xval, yval, F, K, rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_model = (F, K, conv, lin, mean, std)
    F, K, conv, lin, mean, std = best_model

    # Retrain on full train set with best config
    conv, lin, mean, std, _ = train_one_config(X, y, Xval, yval, F, K, rng)

    # Export weights
    # Magic: 0x434F4E56 ('CONV'), version=1
    hdr = struct.pack("<4I", 0x434F4E56, 1, 1, 64)  # magic, version, in_ch, in_len
    hdr += struct.pack("<3I", F, K, 2)  # num_filters, kernel_size, num_classes
    hdr += struct.pack("<2f", mean, std)
    out = hdr
    out += conv.W.astype("<f4").tobytes()
    out += conv.b.astype("<f4").tobytes()
    out += lin.W.astype("<f4").tobytes()
    out += lin.b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: Conv1D(F filters, kernel K, padding same) -> ReLU -> GlobalAvgPool -> Linear(2).
 * Weights format (little-endian):
 *   uint32_t magic=0x434F4E56, version=1, in_ch=1, in_len=64
 *   uint32_t F, K, C (=2)
 *   float32 mean, std
 *   float32 conv_W[F][K]   (in_ch=1)
 *   float32 conv_b[F]
 *   float32 fc_W[F][2]
 *   float32 fc_b[2] */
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
    uint32_t *hdu = (uint32_t *)wb;
    if (nw < 24 || hdu[0] != 0x434F4E56 || hdu[1] != 1 || hdu[2] != 1 || hdu[3] != 64) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    uint32_t F = hdu[4], K = hdu[5], C = hdu[6];
    if (C != 2 || K % 2 == 0 || K > 64 || F == 0 || F > 64) {
        fprintf(stderr, "bad architecture params\n"); return 3;
    }
    float *pf = (float *)(hdu + 7);
    float mean = pf[0], std = pf[1];
    float *conv_W = pf + 2;                     // [F][K]
    float *conv_b = conv_W + F * K;             // [F]
    float *fc_W   = conv_b + F;                 // [F][2]
    float *fc_b   = fc_W + F * 2;               // [2]
    long expected = 24 + 4 * (2 + F * K + F + F * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(64 * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(2 * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - mean) / std;

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < 64) sum += in_f[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < 64; t++) s += conv_out[t * F + f];
            pooled[f] = s / 64.0f;
        }

        // linear layer
        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_W[f * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```