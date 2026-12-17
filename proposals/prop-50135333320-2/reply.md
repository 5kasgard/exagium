```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes.
Why: Anomalies (spike, level shift, frequency change) are local or global temporal patterns; a small CNN captures them better than a linear model while staying extremely lightweight (~200 params, <1k FLOPs/item).
Failure signal: Dev accuracy ≤ label-linear or inference cost >2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-byte z-score -> Conv1d(1, 8, kernel=5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(8, 2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
# Hyperparameter grid for tuning split
GRID = [
    {"filters": 4, "kernel": 3},
    {"filters": 8, "kernel": 5},
    {"filters": 8, "kernel": 7},
    {"filters": 16, "kernel": 5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_params(X):
    """X: (n, d) uint8 -> mean[d], std[d]"""
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def normalize(X, mu, sd):
    return (X.astype(np.float32) - mu) / sd

class CNN1D:
    def __init__(self, d, filters, kernel, rng):
        self.d, self.filters, self.kernel = d, filters, kernel
        self.pad = kernel // 2
        # conv weights: (filters, kernel)
        self.W1 = (rng.uniform(-1, 1, (filters, kernel)) * math.sqrt(6.0 / kernel)).astype(np.float32)
        self.b1 = np.zeros(filters, np.float32)
        # linear: (filters, 2)
        self.W2 = (rng.uniform(-1, 1, (filters, 2)) * math.sqrt(6.0 / filters)).astype(np.float32)
        self.b2 = np.zeros(2, np.float32)
        self.params = [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        # X: (n, d) normalized
        n = X.shape[0]
        # conv: im2col
        k = self.kernel
        pad = self.pad
        Xpad = np.pad(X, ((0,0),(pad,pad)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(Xpad, k, axis=1)  # (n, d, k)
        # (n, d, k) @ (filters, k)^T -> (n, d, filters)
        conv = np.einsum('ndk,fk->ndf', cols, self.W1) + self.b1
        relu = np.maximum(conv, 0)
        # global max pool over d
        pooled = relu.max(axis=1)  # (n, filters)
        logits = pooled @ self.W2 + self.b2  # (n, 2)
        return logits, pooled, relu, conv

    def loss_grad(self, logits, y):
        # softmax cross-entropy gradient
        n = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs.astype(np.float32) / n

    def backward(self, X, y, logits, pooled, relu, conv):
        n = X.shape[0]
        k = self.kernel
        pad = self.pad
        g_logits = self.loss_grad(logits, y)  # (n, 2)
        # linear grads
        g_W2 = pooled.T @ g_logits  # (filters, 2)
        g_b2 = g_logits.sum(axis=0)
        g_pooled = g_logits @ self.W2.T  # (n, filters)
        # max pool grad: route gradient to max positions
        g_relu = np.zeros_like(relu)
        max_idx = relu.argmax(axis=1)  # (n, filters)
        for i in range(n):
            for f in range(self.filters):
                g_relu[i, max_idx[i, f], f] = g_pooled[i, f]
        # ReLU grad
        g_conv = g_relu * (conv > 0)
        # conv grads
        Xpad = np.pad(X, ((0,0),(pad,pad)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(Xpad, k, axis=1)  # (n, d, k)
        g_W1 = np.einsum('ndk,ndf->fk', cols, g_conv)  # (filters, k)
        g_b1 = g_conv.sum(axis=(0,1))
        # input grad not needed
        return [g_W1, g_b1, g_W2, g_b2]

def evaluate(model, X, y):
    logits, _, _, _ = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, d, filters, kernel, rng, epochs=MAX_EPOCHS):
    model = CNN1D(d, filters, kernel, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    t = 0
    best_val = -1.0
    best_params = None
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, relu, conv = model.forward(xb)
            grads = model.backward(xb, yb, logits, pooled, relu, conv)
            t += 1
            for i, (p, gr) in enumerate(zip(model.params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in model.params]
    # restore best
    for p, bp in zip(model.params, best_params):
        p[:] = bp
    return model, best_val

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # compute normalization on full training set (as per card: tuning split only for settings, but normalization on all train? We'll use full train for norm)
    mu, sd = zscore_params(X)
    Xn = normalize(X, mu, sd)
    X_tr_n, X_val_n = Xn[:split], Xn[split:]

    rng = np.random.default_rng(SEED)
    best_model = None
    best_cfg = None
    best_acc = -1.0
    for cfg in GRID:
        # deterministic per config
        cfg_rng = np.random.default_rng(SEED + hash((cfg["filters"], cfg["kernel"])) % 2**32)
        model, val_acc = train_model(X_tr_n, y_tr, X_val_n, y_val, d, cfg["filters"], cfg["kernel"], cfg_rng, epochs=30)
        if val_acc > best_acc:
            best_acc = val_acc
            best_cfg = cfg
            best_model = model

    # retrain on all data with best config
    print(f"Best config: {best_cfg}, val_acc={best_acc:.4f}", file=sys.stderr)
    full_rng = np.random.default_rng(SEED + 12345)
    final_model, _ = train_model(Xn, y, Xn, y, d, best_cfg["filters"], best_cfg["kernel"], full_rng, epochs=MAX_EPOCHS)

    # export weights
    # magic: 0x434E4E31 ('CNN1')
    magic = 0x434E4E31
    filters = best_cfg["filters"]
    kernel = best_cfg["kernel"]
    C = 2
    W1, b1, W2, b2 = final_model.params
    # flatten in order: mu[d], sd[d], W1[filters*k], b1[filters], W2[filters*C], b2[C]
    blob = struct.pack("<5i", magic, d, filters, kernel, C)
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += W1.astype("<f4").tobytes()
    blob += b1.astype("<f4").tobytes()
    blob += W2.astype("<f4").tobytes()
    blob += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class (0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, filters, kernel, C
 *   float32 mu[d], sd[d]
 *   float32 W1[filters][kernel], b1[filters]
 *   float32 W2[filters][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], filters = hd[2], kernel = hd[3], C = hd[4];
    int pad = kernel / 2;
    long expected = 20 + 4L * (2L * d + (long)filters * kernel + filters + (long)filters * C + C);
    if (C != 2 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (long)filters * kernel;
    const float *W2 = b1 + filters;
    const float *b2 = W2 + (long)filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * filters);
    float *pooled = malloc(sizeof(float) * filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv + ReLU
        for (int f = 0; f < filters; f++) {
            const float *w = W1 + f * kernel;
            float bias = b1[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * filters + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < filters; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * filters + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < filters; f++) {
                sum += pooled[f] * W2[f * C + c];
            }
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