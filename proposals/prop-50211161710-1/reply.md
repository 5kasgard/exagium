```hypothesis
Family: label-cnn1d (1D convolutional net with global max-pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that 1D convolutions capture better than per-byte linear models. A small CNN (16 filters, kernel 5) adds only ~130 parameters, keeping inference fast.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may not be local or the model is too constrained.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning on last 20% of train.in
GRID = {
    "C1": [8, 16],
    "K": [3, 5],
    "lr": [1e-3, 3e-3],
    "epochs_tune": 30,
    "epochs_full": 100,
    "batch": 64,
    "L2": 1e-4,
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    # X: (n, d) uint8 -> float32 normalized to [-1, 1]
    return (X.astype(np.float32) - 127.5) / 127.5

class CNN:
    def __init__(self, d, C1, K, C, lr, L2):
        self.d, self.C1, self.K, self.C = d, C1, K, C
        self.lr, self.L2 = lr, L2
        # He initialization for conv weights
        self.W_conv = RNG.normal(0, math.sqrt(2.0 / K), (C1, K)).astype(np.float32)
        self.b_conv = np.zeros(C1, np.float32)
        self.W_fc = RNG.normal(0, math.sqrt(2.0 / C1), (C1, C)).astype(np.float32)
        self.b_fc = np.zeros(C, np.float32)
        # Adam state
        self.mWc, self.vWc = np.zeros_like(self.W_conv), np.zeros_like(self.W_conv)
        self.mbc, self.vbc = np.zeros_like(self.b_conv), np.zeros_like(self.b_conv)
        self.mWf, self.vWf = np.zeros_like(self.W_fc), np.zeros_like(self.W_fc)
        self.mbf, self.vbf = np.zeros_like(self.b_fc), np.zeros_like(self.b_fc)
        self.t = 0

    def forward(self, x, train=True):
        # x: (batch, d)
        n = x.shape[0]
        P = self.d - self.K + 1
        conv_out = np.zeros((n, self.C1, P), np.float32)
        for c in range(self.C1):
            for p in range(P):
                conv_out[:, c, p] = np.dot(x[:, p:p+self.K], self.W_conv[c]) + self.b_conv[c]
        relu_out = np.maximum(conv_out, 0)
        # global max pooling
        pool_out = np.max(relu_out, axis=2)  # (n, C1)
        if train:
            # store indices for backward
            self.max_idx = np.argmax(relu_out, axis=2)  # (n, C1)
            self.relu_mask = (conv_out > 0)
        scores = pool_out @ self.W_fc + self.b_fc  # (n, C)
        return scores, pool_out, relu_out, conv_out

    def loss_grad(self, scores, y):
        # softmax cross-entropy gradient
        n = scores.shape[0]
        max_s = np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs / n  # (n, C)

    def backward(self, x, y, d_scores, pool_out, relu_out, conv_out):
        n = x.shape[0]
        P = self.d - self.K + 1
        # fc gradients
        dW_fc = pool_out.T @ d_scores + self.L2 * self.W_fc
        db_fc = np.sum(d_scores, axis=0)
        # backprop to pool_out
        d_pool = d_scores @ self.W_fc.T  # (n, C1)
        # backprop through max pooling
        d_relu = np.zeros_like(relu_out)
        for i in range(n):
            for c in range(self.C1):
                p = self.max_idx[i, c]
                d_relu[i, c, p] = d_pool[i, c]
        # backprop through ReLU
        d_conv = d_relu * self.relu_mask
        # conv gradients
        dW_conv = np.zeros_like(self.W_conv)
        db_conv = np.zeros_like(self.b_conv)
        for c in range(self.C1):
            for p in range(P):
                # d_conv[:, c, p] is (n,)
                # gradient for W_conv[c] += sum_i d_conv[i,c,p] * x[i, p:p+K]
                dW_conv[c] += d_conv[:, c, p] @ x[:, p:p+self.K]
                db_conv[c] += np.sum(d_conv[:, c, p])
        dW_conv += self.L2 * self.W_conv
        return dW_conv, db_conv, dW_fc, db_fc

    def adam_step(self, dW_conv, db_conv, dW_fc, db_fc):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for param, grad, m, v in [
            (self.W_conv, dW_conv, self.mWc, self.vWc),
            (self.b_conv, db_conv, self.mbc, self.vbc),
            (self.W_fc, dW_fc, self.mWf, self.vWf),
            (self.b_fc, db_fc, self.mbf, self.vbf),
        ]:
            m *= beta1; m += (1 - beta1) * grad
            v *= beta2; v += (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X, y, d, C1, K, C, lr, L2, epochs, batch):
    model = CNN(d, C1, K, C, lr, L2)
    n = X.shape[0]
    for _ in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            scores, pool_out, relu_out, conv_out = model.forward(xb)
            d_scores = model.loss_grad(scores, yb)
            dW_conv, db_conv, dW_fc, db_fc = model.backward(xb, yb, d_scores, pool_out, relu_out, conv_out)
            model.adam_step(dW_conv, db_conv, dW_fc, db_fc)
    return model

def evaluate(model, X, y):
    scores, _, _, _ = model.forward(X, train=False)
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = n // 5
    X_train, y_train = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]
    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    best_acc, best_cfg, best_model = -1, None, None
    for C1 in GRID["C1"]:
        for K in GRID["K"]:
            for lr in GRID["lr"]:
                model = train_model(X_train_n, y_train, d, C1, K, C, lr, GRID["L2"], GRID["epochs_tune"], GRID["batch"])
                acc = evaluate(model, X_val_n, y_val)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (C1, K, lr)
                    best_model = model
    print(f"Tuned: C1={best_cfg[0]}, K={best_cfg[1]}, lr={best_cfg[2]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    X_full_n = normalize(X)
    final_model = train_model(X_full_n, y, d, best_cfg[0], best_cfg[1], C, best_cfg[2], GRID["L2"], GRID["epochs_full"], GRID["batch"])

    # Save weights: magic, d, C1, K, C, then arrays
    magic = 0x434E4E31  # "CNN1"
    C1, K, lr = best_cfg
    header = struct.pack("<5i", magic, d, C1, K, C)
    conv_filters = final_model.W_conv.astype("<f4").tobytes()
    conv_bias = final_model.b_conv.astype("<f4").tobytes()
    fc_weights = final_model.W_fc.astype("<f4").tobytes()
    fc_bias = final_model.b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + conv_filters + conv_bias + fc_weights + fc_bias)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: 1D CNN with global max-pooling.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C1 = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || C1 <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20 + 4L * ((long)C1 * K + C1 + (long)C1 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)C1 * K;
    const float *W_fc = b_conv + C1;
    const float *b_fc = W_fc + (long)C1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(C1 * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(C1 * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize to [-1, 1]
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - 127.5f) / 127.5f;
        // convolution + ReLU
        int P = d - K + 1;
        for (int c = 0; c < C1; c++) {
            float max_val = -1e30f;
            for (int p = 0; p < P; p++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < K; kk++) sum += xnorm[p + kk] * W_conv[c * K + kk];
                float relu = sum > 0 ? sum : 0;
                conv_out[c * P + p] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[c] = max_val;
        }
        // fully connected
        for (int cl = 0; cl < C; cl++) {
            float sum = b_fc[cl];
            for (int c = 0; c < C1; c++) sum += pool_out[c] * W_fc[c * C + cl];
            scores[cl] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```