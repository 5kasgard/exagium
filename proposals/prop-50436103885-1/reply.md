```hypothesis
Family: label-cnn1d. A 1D CNN with weight sharing across time captures local temporal patterns (spikes, frequency changes) better than per-position embeddings. Global max pooling gives translation invariance for spike location. Fewer parameters than label-linear with H>0, so lower inference cost. If dev accuracy does not beat label-linear (H=64) by >0.5% or inference cost exceeds 2x, the hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(K filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(C).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format: magic 0x434E4E31, d, C, K, ksize; float32 mean[d], std[d], conv_w[K][ksize], conv_b[K], fc_w[C][K], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"K": 8, "ksize": 3, "lr": 1e-3, "epochs": 30},
    {"K": 16, "ksize": 3, "lr": 1e-3, "epochs": 30},
    {"K": 16, "ksize": 5, "lr": 1e-3, "epochs": 30},
    {"K": 32, "ksize": 5, "lr": 3e-3, "epochs": 30},
]
BATCH = 64
SEED = 1
FINAL_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN:
    def __init__(self, d, C, K, ksize, rng):
        self.d, self.C, self.K, self.ksize = d, C, K, ksize
        self.pad = ksize // 2
        # conv weights: (K, ksize)
        self.conv_w = rng.normal(0, math.sqrt(2.0 / ksize), (K, ksize)).astype(np.float32)
        self.conv_b = np.zeros(K, np.float32)
        # fc weights: (C, K)
        self.fc_w = rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32)
        self.fc_b = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.conv_w, self.conv_b, self.fc_w, self.fc_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x, train=True):
        """x: (N, d) normalized float32. Returns logits (N, C) and cache for backward."""
        N = x.shape[0]
        # reshape to (N, 1, d)
        x = x.reshape(N, 1, self.d)
        # pad
        x_pad = np.pad(x, ((0,0), (0,0), (self.pad, self.pad)), mode='constant')
        # conv
        conv_out = np.zeros((N, self.K, self.d), np.float32)
        for i in range(self.d):
            window = x_pad[:, 0, i:i+self.ksize]  # (N, ksize)
            conv_out[:, :, i] = window @ self.conv_w.T + self.conv_b
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # global max pooling
        pool_out = np.max(relu_out, axis=2)  # (N, K)
        # linear
        logits = pool_out @ self.fc_w.T + self.fc_b  # (N, C)
        cache = (x, x_pad, conv_out, relu_out, pool_out) if train else None
        return logits, cache

    def backward(self, cache, grad_logits):
        """grad_logits: (N, C). Returns gradients for params."""
        x, x_pad, conv_out, relu_out, pool_out = cache
        N = x.shape[0]
        # fc grads
        grad_fc_w = grad_logits.T @ pool_out  # (C, K)
        grad_fc_b = grad_logits.sum(axis=0)   # (C,)
        grad_pool = grad_logits @ self.fc_w   # (N, K)
        # max pool grad: route gradient to max positions
        grad_relu = np.zeros_like(relu_out)
        # find max indices along time axis
        max_idx = np.argmax(relu_out, axis=2)  # (N, K)
        for n in range(N):
            for k in range(self.K):
                grad_relu[n, k, max_idx[n, k]] = grad_pool[n, k]
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)
        # conv grads
        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = np.zeros_like(self.conv_b)
        grad_x_pad = np.zeros_like(x_pad)
        for i in range(self.d):
            window = x_pad[:, 0, i:i+self.ksize]  # (N, ksize)
            grad_conv_i = grad_conv[:, :, i]      # (N, K)
            grad_conv_w += grad_conv_i.T @ window
            grad_conv_b += grad_conv_i.sum(axis=0)
            grad_x_pad[:, 0, i:i+self.ksize] += grad_conv_i @ self.conv_w
        # remove padding
        grad_x = grad_x_pad[:, :, self.pad:self.pad+self.d].reshape(N, self.d)
        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b], grad_x

    def adam_step(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(model, X, y):
    logits, _ = model.forward(X, train=False)
    preds = np.argmax(logits, axis=1)
    return np.mean(preds == y)

def train_model(model, X_tr, y_tr, X_val, y_val, lr, epochs):
    rng = np.random.default_rng(SEED)
    n = X_tr.shape[0]
    best_val = 0.0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(xb)
            # cross-entropy gradient
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads, _ = model.backward(cache, grad_logits)
            model.adam_step(grads, lr)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
    return best_val

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    # normalize per position on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_tr_n = (X_tr - mean) / std
    X_val_n = (X_val - mean) / std
    # hyperparameter search
    rng = np.random.default_rng(SEED)
    best_cfg, best_acc = None, -1.0
    for cfg in GRID:
        model = CNN(d, C, cfg["K"], cfg["ksize"], rng)
        acc = train_model(model, X_tr_n, y_tr, X_val_n, y_val, cfg["lr"], cfg["epochs"])
        if acc > best_acc:
            best_acc, best_cfg = acc, cfg
    # retrain on full data with best config
    X_full_n = (X - mean) / std
    model = CNN(d, C, best_cfg["K"], best_cfg["ksize"], rng)
    train_model(model, X_full_n, y, X_val_n, y_val, best_cfg["lr"], FINAL_EPOCHS)
    # save weights
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<5i", magic, d, C, best_cfg["K"], best_cfg["ksize"])
    blob = (hdr +
            mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            model.conv_w.astype("<f4").tobytes() +
            model.conv_b.astype("<f4").tobytes() +
            model.fc_w.astype("<f4").tobytes() +
            model.fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output: one byte class index.
 * Weights format: magic 0x434E4E31, int32 d, C, K, ksize; float32 mean[d], std[d],
 * conv_w[K][ksize], conv_b[K], fc_w[C][K], fc_b[C]. All little-endian. */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], K = hdr[3], ksize = hdr[4];
    int pad = ksize / 2;
    if (C < 1 || C > 256 || K < 1 || ksize < 1 || ksize % 2 == 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    size_t expected = 20 +
        (size_t)d * 4 * 2 +           // mean, std
        (size_t)K * ksize * 4 +       // conv_w
        (size_t)K * 4 +               // conv_b
        (size_t)C * K * 4 +           // fc_w
        (size_t)C * 4;                // fc_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *conv_w = p; p += (size_t)K * ksize;
    const float *conv_b = p; p += K;
    const float *fc_w = p; p += (size_t)C * K;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((size_t)K * d * sizeof(float));
    float *pool_out = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < ksize; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? in_f[idx] : 0.0f;
                    sum += val * conv_w[f * ksize + kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < K; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pool_out[f] * fc_w[c * K + f];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```