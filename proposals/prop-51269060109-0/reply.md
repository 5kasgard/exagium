```hypothesis
The anomaly task involves 64-sample time-series windows where 10% contain injected spikes, level shifts, or frequency changes. A linear model on per-sample features cannot capture local temporal patterns (e.g., a spike affecting a few adjacent samples). A tiny 1D CNN with a few filters (e.g., 8 filters of kernel size 5) followed by global max‑pooling and a linear classifier can detect such local anomalies while remaining extremely fast at inference. If dev accuracy does not exceed the linear baseline by at least 0.5 percentage points, the added complexity is not justified.
```

```python
"""label-conv1d: 1D CNN with global max-pooling for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyper‑parameters chosen on the tuning split (last 20% of train.in)
CONFIGS = [
    {"num_filters": 8, "kernel_size": 5, "lr": 1e-3, "batch": 64, "max_epochs": 30},
    {"num_filters": 16, "kernel_size": 5, "lr": 1e-3, "batch": 64, "max_epochs": 30},
    {"num_filters": 8, "kernel_size": 3, "lr": 1e-3, "batch": 64, "max_epochs": 30},
]
PATIENCE = 5
MAGIC = 0x434E5631  # 'CNV1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class Conv1DModel:
    def __init__(self, d, C, num_filters, kernel_size, rng):
        self.d = d
        self.C = C
        self.F = num_filters
        self.K = kernel_size
        self.L_out = d - kernel_size + 1
        # He initialization
        self.conv_W = (rng.uniform(-1, 1, (self.F, self.K)) * math.sqrt(6.0 / self.K)).astype(np.float32)
        self.conv_b = np.zeros(self.F, np.float32)
        self.dense_W = (rng.uniform(-1, 1, (self.F, C)) * math.sqrt(6.0 / self.F)).astype(np.float32)
        self.dense_b = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.conv_W, self.conv_b, self.dense_W, self.dense_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        """X: (N, d) float32 normalized. Returns logits (N, C), and cache for backward."""
        N = X.shape[0]
        # Convolution
        conv_out = np.zeros((N, self.L_out, self.F), np.float32)
        for f in range(self.F):
            for k in range(self.K):
                conv_out[:, :, f] += X[:, k:k + self.L_out] * self.conv_W[f, k]
            conv_out[:, :, f] += self.conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling
        pool_idx = np.argmax(relu_out, axis=1)  # (N, F)
        pool_out = relu_out[np.arange(N)[:, None], pool_idx, np.arange(self.F)]  # (N, F)
        # Dense
        logits = pool_out @ self.dense_W + self.dense_b  # (N, C)
        cache = (X, conv_out, relu_out, pool_idx, pool_out)
        return logits, cache

    def loss_grad(self, logits, y):
        """Cross-entropy gradient wrt logits."""
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # (N, C)

    def backward(self, cache, dlogits):
        X, conv_out, relu_out, pool_idx, pool_out = cache
        N = X.shape[0]
        # Dense gradients
        ddense_W = pool_out.T @ dlogits
        ddense_b = dlogits.sum(axis=0)
        dpool = dlogits @ self.dense_W.T  # (N, F)
        # Max-pooling gradient
        drelu = np.zeros_like(conv_out)
        drelu[np.arange(N)[:, None], pool_idx, np.arange(self.F)] = dpool
        # ReLU gradient
        dconv = drelu * (conv_out > 0)
        # Convolution gradients
        dconv_W = np.zeros_like(self.conv_W)
        dconv_b = dconv.sum(axis=(0, 1))
        for f in range(self.F):
            for k in range(self.K):
                dconv_W[f, k] = np.sum(dconv[:, :, f] * X[:, k:k + self.L_out])
        return [dconv_W, dconv_b, ddense_W, ddense_b]

    def adam_step(self, grads, lr):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def get_weights(self):
        return self.conv_W, self.conv_b, self.dense_W, self.dense_b

    def set_weights(self, conv_W, conv_b, dense_W, dense_b):
        self.conv_W[:] = conv_W
        self.conv_b[:] = conv_b
        self.dense_W[:] = dense_W
        self.dense_b[:] = dense_b


def evaluate(model, X, y, batch=256):
    correct = 0
    total = 0
    for i in range(0, len(X), batch):
        logits, _ = model.forward(X[i:i + batch])
        pred = logits.argmax(axis=1)
        correct += (pred == y[i:i + batch]).sum()
        total += len(pred)
    return correct / total


def train_config(config, X_train, y_train, X_tune, y_tune, mean, std, rng):
    model = Conv1DModel(X_train.shape[1], 2, config["num_filters"], config["kernel_size"], rng)
    best_acc = -1
    best_weights = None
    best_epoch = 0
    wait = 0
    n = len(X_train)
    for epoch in range(config["max_epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, config["batch"]):
            idx = order[s:s + config["batch"]]
            logits, cache = model.forward(X_train[idx])
            dlogits = model.loss_grad(logits, y_train[idx])
            grads = model.backward(cache, dlogits)
            model.adam_step(grads, config["lr"])
        acc = evaluate(model, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_weights = [p.copy() for p in model.params]
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.set_weights(*best_weights)
    return model, best_acc, best_epoch + 1  # epochs are 0-indexed


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Normalization on the *entire* training set (as will be used for final model)
    X_float = X.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std

    # Tuning split: last 20% in file order
    n = len(X_norm)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_tune, y_tune = X_norm[tune_idx], y[tune_idx]

    # Search over configs
    best_model = None
    best_acc = -1
    best_epochs = 0
    for cfg in CONFIGS:
        model, acc, epochs = train_config(cfg, X_train, y_train, X_tune, y_tune, mean, std, rng)
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_epochs = epochs

    # Retrain best config on all data for the same number of epochs
    final_cfg = next(c for c in CONFIGS if c["num_filters"] == best_model.F and c["kernel_size"] == best_model.K)
    final_model = Conv1DModel(d, C, best_model.F, best_model.K, rng)
    final_model.set_weights(*best_model.get_weights())
    n_all = len(X_norm)
    for epoch in range(best_epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, final_cfg["batch"]):
            idx = order[s:s + final_cfg["batch"]]
            logits, cache = final_model.forward(X_norm[idx])
            dlogits = final_model.loss_grad(logits, y[idx])
            grads = final_model.backward(cache, dlogits)
            final_model.adam_step(grads, final_cfg["lr"])

    conv_W, conv_b, dense_W, dense_b = final_model.get_weights()

    # Write weights.bin
    # Header: magic, d, F, K, C
    header = struct.pack("<5i", MAGIC, d, final_model.F, final_model.K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_W.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class per record. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int L_out = d - K + 1;
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *dense_W = conv_b + F;
    const float *dense_b = dense_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + max pooling per filter
        for (int f = 0; f < F; f++) {
            float max_val = -INFINITY;
            for (int p = 0; p < L_out; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * conv_W[(long)f * K + kk];
                }
                if (sum > 0.0f) { // ReLU
                    if (sum > max_val) max_val = sum;
                } else {
                    if (0.0f > max_val) max_val = 0.0f;
                }
            }
            pooled[f] = max_val;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * dense_W[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```