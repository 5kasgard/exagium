```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). 
Why: The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A small 1D CNN can learn translation-invariant detectors for such patterns, which a linear model on raw bytes cannot. Global max pooling aggregates the strongest response per filter, giving a compact representation for the final linear classifier. 
Failure signal: If dev accuracy does not exceed label-linear (which is a strong baseline) or if inference cost per item exceeds ~2x label-linear due to the convolution loops.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (d bytes) -> normalize to [-1,1] -> Conv1d(K filters, kernel L, stride 1, no padding) -> ReLU
-> GlobalMaxPool over time -> Linear(C classes). Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs up to 100).
Hyperparameters (K, L) chosen on last 20% of train.in (validation), then retrained on all train.
Weights format: magic=0x31564E43 ('CNV1'), int32 d, K, L, C; float32 conv_w[K*L], conv_b[K], lin_w[C*K], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100
# Hyperparameter grid for validation
K_CHOICES = [4, 8, 16]
L_CHOICES = [3, 5, 7]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X):  # X: (n, d) uint8 -> (n, d) float32 in [-1,1]
    return ((X.astype(np.float32) - 127.5) / 127.5)


class Conv1DModel:
    def __init__(self, d, K, L, C, rng):
        self.d, self.K, self.L, self.C = d, K, L, C
        # He init for ReLU
        self.conv_w = (rng.uniform(-1, 1, (K, L)) * math.sqrt(2.0 / L)).astype(np.float32)
        self.conv_b = np.zeros(K, np.float32)
        self.lin_w = (rng.uniform(-1, 1, (C, K)) * math.sqrt(2.0 / K)).astype(np.float32)
        self.lin_b = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.conv_w, self.conv_b, self.lin_w, self.lin_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):  # x: (n, d) float32
        n, d = x.shape
        assert d == self.d
        # Conv1d: (n, d) -> (n, d-L+1, K)
        T = d - self.L + 1
        conv_out = np.zeros((n, T, self.K), np.float32)
        for k in range(self.K):
            w = self.conv_w[k]
            b = self.conv_b[k]
            for t in range(T):
                conv_out[:, t, k] = np.dot(x[:, t:t+self.L], w) + b
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time -> (n, K)
        pool_out = relu_out.max(axis=1)
        # Linear
        logits = pool_out @ self.lin_w.T + self.lin_b  # (n, C)
        return logits, (x, conv_out, relu_out, pool_out)

    def backward(self, cache, y, grad_logits):  # grad_logits: (n, C)
        x, conv_out, relu_out, pool_out = cache
        n = x.shape[0]
        # Linear grad
        grad_lin_w = grad_logits.T @ pool_out / n + L2 * self.lin_w
        grad_lin_b = grad_logits.sum(axis=0) / n
        grad_pool = grad_logits @ self.lin_w  # (n, K)
        # Max pool grad: pass gradient only to max positions
        grad_relu = np.zeros_like(relu_out)
        for k in range(self.K):
            max_pos = np.argmax(relu_out[:, :, k], axis=1)  # (n,)
            grad_relu[np.arange(n), max_pos, k] = grad_pool[:, k]
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)
        # Conv grad
        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = np.zeros_like(self.conv_b)
        T = self.d - self.L + 1
        for k in range(self.K):
            grad_conv_b[k] = grad_conv[:, :, k].sum() / n
            for t in range(T):
                grad_conv_w[k] += np.dot(grad_conv[:, t, k], x[:, t:t+self.L]) / n
        grad_conv_w += L2 * self.conv_w
        return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    def update(self, grads):
        self.t += 1
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, x):
        logits, _ = self.forward(x)
        return logits.argmax(axis=1)

    def accuracy(self, x, y):
        return (self.predict(x) == y).mean()


def train_model(model, X, y, epochs):
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = model.backward(cache, yb, grad_logits)
            model.update(grads)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # Split: last 20% for validation
    val_size = n_all // 5
    X_train, X_val = X_all[:-val_size], X_all[-val_size:]
    y_train, y_val = y_all[:-val_size], y_all[-val_size:]
    X_train_f = normalize(X_train)
    X_val_f = normalize(X_val)

    # Grid search
    best_acc = -1
    best_K, best_L = K_CHOICES[0], L_CHOICES[0]
    for K in K_CHOICES:
        for L in L_CHOICES:
            if L > d:
                continue
            rng = np.random.default_rng(SEED)
            model = Conv1DModel(d, K, L, C, rng)
            epochs = min(MAX_EPOCHS, math.ceil(600000 / X_train_f.shape[0]))
            train_model(model, X_train_f, y_train, epochs)
            acc = model.accuracy(X_val_f, y_val)
            if acc > best_acc:
                best_acc = acc
                best_K, best_L = K, L
    print(f"Selected K={best_K}, L={best_L}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    X_all_f = normalize(X_all)
    rng = np.random.default_rng(SEED)
    model = Conv1DModel(d, best_K, best_L, C, rng)
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n_all))
    train_model(model, X_all_f, y_all, epochs)

    # Save weights
    magic = 0x31564E43  # 'CNV1' little-endian
    header = struct.pack("<5i", magic, d, best_K, best_L, C)
    # Flatten in order: conv_w (K*L), conv_b (K), lin_w (C*K), lin_b (C)
    conv_w = model.conv_w.astype("<f4").ravel()
    conv_b = model.conv_b.astype("<f4")
    lin_w = model.lin_w.astype("<f4").ravel()
    lin_b = model.lin_b.astype("<f4")
    weights = header + conv_w.tobytes() + conv_b.tobytes() + lin_w.tobytes() + lin_b.tobytes()
    open(sys.argv[4], "wb").write(weights)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class index (0 or 1).
 * Weights format: magic 0x31564E43, int32 d, K, L, C; float32 conv_w[K*L], conv_b[K], lin_w[C*K], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x31564E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || L < 1 || L > d) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L + 4L * ((long)K * L + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)K * L;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * K * (d - L + 1));
    float *pool_out = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and compute conv1d + ReLU
        int T = d - L + 1;
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++) {
                    float xv = (xi[t + l] - 127.5f) / 127.5f;
                    sum += xv * conv_w[(long)f * L + l];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[(long)f * T + t] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) {
                sum += pool_out[f] * lin_w[(long)c * K + f];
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