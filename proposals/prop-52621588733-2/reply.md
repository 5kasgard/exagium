```hypothesis
Family: label-conv1d (1D convolutional network with global max pooling). 
Why: The anomalies (spike, level shift, frequency change) exhibit local or global temporal patterns that a linear per-byte model cannot capture efficiently. A small 1D CNN with shared filters can detect spikes via high-frequency responses and level shifts via low-frequency responses, while being extremely lightweight (few hundred parameters). 
Failure signal: If dev accuracy does not exceed label-linear (which uses per-byte lookup tables) or if inference cost per item exceeds label-linear significantly, the hypothesis is wrong.
```

```python
"""label-conv1d: 1D CNN with global max pooling for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for validation split (last 20% of train.in)
KERNEL_SIZES = [3, 5, 7]
NUM_FILTERS_LIST = [4, 8, 16]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SEARCH_EPOCHS = 30
FINAL_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000  # same as label-linear

MAGIC = 0x434E4E31  # 'CNN1' in little-endian bytes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Conv1DModel:
    def __init__(self, d, kernel_size, num_filters, num_classes, rng):
        self.d = d
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.num_classes = num_classes
        self.T = d - kernel_size + 1  # conv output length
        # He initialization for ReLU
        scale = math.sqrt(2.0 / kernel_size)
        self.conv_W = (rng.normal(0, scale, (num_filters, kernel_size))).astype(np.float32)
        self.conv_b = np.zeros(num_filters, np.float32)
        scale2 = math.sqrt(2.0 / num_filters)
        self.lin_W = (rng.normal(0, scale2, (num_filters, num_classes))).astype(np.float32)
        self.lin_b = np.zeros(num_classes, np.float32)
        # Per-position normalization (filled later)
        self.mean = np.zeros(d, np.float32)
        self.std = np.ones(d, np.float32)

    def forward(self, X, training=False):
        # X: (B, d) normalized float32
        B = X.shape[0]
        # Convolution
        Z = np.zeros((B, self.num_filters, self.T), np.float32)
        for f in range(self.num_filters):
            w = self.conv_W[f]
            b = self.conv_b[f]
            for t in range(self.T):
                Z[:, f, t] = np.dot(X[:, t:t+self.kernel_size], w) + b
        # ReLU
        A = np.maximum(Z, 0)
        # Global max pooling + argmax for backward
        if training:
            pool_out = np.max(A, axis=2)
            argmax = np.argmax(A, axis=2)
            return pool_out, argmax, Z
        else:
            pool_out = np.max(A, axis=2)
            return pool_out

    def backward(self, X, y, pool_out, argmax, Z):
        B = X.shape[0]
        # Linear layer gradients
        logits = pool_out @ self.lin_W + self.lin_b
        # Softmax + cross-entropy
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        dlogits = (probs / B).astype(np.float32)
        # Linear weight gradients
        dlin_W = pool_out.T @ dlogits + L2 * self.lin_W
        dlin_b = np.sum(dlogits, axis=0)
        # Backprop to pooling
        dpool = dlogits @ self.lin_W.T  # (B, F)
        # Backprop through max pooling
        dA = np.zeros_like(Z)
        for b in range(B):
            for f in range(self.num_filters):
                t = argmax[b, f]
                dA[b, f, t] = dpool[b, f]
        # Backprop through ReLU
        dZ = dA * (Z > 0)
        # Convolution gradients
        dconv_W = np.zeros_like(self.conv_W)
        dconv_b = np.zeros_like(self.conv_b)
        for f in range(self.num_filters):
            for k in range(self.kernel_size):
                # dconv_W[f,k] = sum_{b,t} dZ[b,f,t] * X[b, t+k]
                val = 0.0
                for t in range(self.T):
                    val += np.dot(dZ[:, f, t], X[:, t+k])
                dconv_W[f, k] = val + L2 * self.conv_W[f, k]
            dconv_b[f] = np.sum(dZ[:, f, :]) + L2 * self.conv_b[f]
        return dconv_W, dconv_b, dlin_W, dlin_b

    def update(self, grads, lr, t, m, v):
        # Adam update for all parameters
        params = [self.conv_W, self.conv_b, self.lin_W, self.lin_b]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] *= 0.9; m[i] += 0.1 * gr
            v[i] *= 0.999; v[i] += 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def evaluate(self, X, y):
        pool_out = self.forward(X)
        logits = pool_out @ self.lin_W + self.lin_b
        preds = np.argmax(logits, axis=1)
        return np.mean(preds == y)

    def pack_weights(self):
        # Header: magic, d, kernel_size, num_filters, num_classes, reserved
        header = struct.pack("<6i", MAGIC, self.d, self.kernel_size, self.num_filters, self.num_classes, 0)
        # Floats: mean, std, conv_W, conv_b, lin_W, lin_b
        floats = np.concatenate([
            self.mean, self.std,
            self.conv_W.ravel(), self.conv_b,
            self.lin_W.ravel(), self.lin_b
        ]).astype("<f4")
        return header + floats.tobytes()

def train_model(X_train, y_train, X_val, y_val, kernel_size, num_filters, rng_seed):
    d = X_train.shape[1]
    num_classes = 2
    rng = np.random.default_rng(rng_seed)
    model = Conv1DModel(d, kernel_size, num_filters, num_classes, rng)
    # Compute normalization on training set
    model.mean = X_train.mean(axis=0).astype(np.float32)
    model.std = X_train.std(axis=0).astype(np.float32)
    model.std[model.std == 0] = 1.0
    # Normalize
    X_train_n = (X_train - model.mean) / model.std
    X_val_n = (X_val - model.mean) / model.std
    n = X_train_n.shape[0]
    max_epochs = min(SEARCH_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    # Adam state
    params = [model.conv_W, model.conv_b, model.lin_W, model.lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train_n[idx]
            yb = y_train[idx]
            pool_out, argmax, Z = model.forward(Xb, training=True)
            grads = model.backward(Xb, yb, pool_out, argmax, Z)
            t += 1
            model.update(grads, LR, t, m, v)
    val_acc = model.evaluate(X_val_n, y_val)
    return model, val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    num_classes = card["classes"]
    assert d == 64 and num_classes == 2
    # Split: last 20% for validation (by file order)
    n = X.shape[0]
    val_size = n // 5  # 800
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]
    print(f"Train: {train_size}, Val: {val_size}", file=sys.stderr)
    best_model = None
    best_acc = -1.0
    best_config = None
    for ks in KERNEL_SIZES:
        for nf in NUM_FILTERS_LIST:
            # Use a deterministic seed per config
            config_seed = SEED * 1000 + ks * 100 + nf
            model, acc = train_model(X_train, y_train, X_val, y_val, ks, nf, config_seed)
            print(f"Config kernel={ks}, filters={nf}: val_acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_model = model
                best_config = (ks, nf)
    print(f"Best config: kernel={best_config[0]}, filters={best_config[1]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full dataset with best config
    rng = np.random.default_rng(SEED)
    final_model = Conv1DModel(d, best_config[0], best_config[1], num_classes, rng)
    final_model.mean = X.mean(axis=0).astype(np.float32)
    final_model.std = X.std(axis=0).astype(np.float32)
    final_model.std[final_model.std == 0] = 1.0
    X_full_n = (X - final_model.mean) / final_model.std
    n_full = X_full_n.shape[0]
    max_epochs = min(FINAL_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n_full))
    params = [final_model.conv_W, final_model.conv_b, final_model.lin_W, final_model.lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_full_n[idx]
            yb = y[idx]
            pool_out, argmax, Z = final_model.forward(Xb, training=True)
            grads = final_model.backward(Xb, yb, pool_out, argmax, Z)
            t += 1
            final_model.update(grads, LR, t, m, v)
    # Write weights
    out_bytes = final_model.pack_weights()
    open(sys.argv[4], "wb").write(out_bytes)
    print(f"Weights written: {len(out_bytes)} bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], kernel_size = hd[2], num_filters = hd[3], num_classes = hd[4];
    if (d != 64 || kernel_size < 1 || kernel_size > d || num_filters < 1 || num_classes != 2) {
        fprintf(stderr, "bad weights: invalid dimensions\n"); return 3;
    }
    int T = d - kernel_size + 1;
    long expected_floats = 2L * d + (long)num_filters * kernel_size + num_filters + (long)num_filters * num_classes + num_classes;
    long expected_size = 24 + expected_floats * 4;
    if (nw != expected_size) { fprintf(stderr, "bad weights: size mismatch (got %ld, expected %ld)\n", nw, expected_size); return 3; }
    float *floats = (float *)(wbuf + 24);
    float *mean = floats;
    float *std = floats + d;
    float *conv_W = floats + 2 * d;
    float *conv_b = conv_W + (long)num_filters * kernel_size;
    float *lin_W = conv_b + num_filters;
    float *lin_b = lin_W + (long)num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * num_filters * T);
    float *pool_out = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * num_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_W + f * kernel_size;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += xnorm[t + kk] * w[kk];
                }
                conv_out[f * T + t] = sum > 0 ? sum : 0;
            }
        }
        // Global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = conv_out[f * T];
            for (int t = 1; t < T; t++) {
                float v = conv_out[f * T + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // Linear layer
        for (int c = 0; c < num_classes; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * lin_W[f * num_classes + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```