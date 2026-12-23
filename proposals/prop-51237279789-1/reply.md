```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that a linear per-sample model cannot capture. A tiny 1D CNN (8 filters, kernel 3) learns local motifs, pools globally, and classifies with ~1500 multiply-adds per item.
Failure: If the optimal kernel size is larger than 5 or the signal-to-noise ratio is too low for local filters to discriminate, the CNN may not beat the linear baseline.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: dequantize -> conv1d(valid, F filters, kernel K) -> ReLU -> global max pool -> linear(2).
Hyperparameters (F, K, lr) chosen on last 20% of train.in, then trained on all data."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter search space (small for speed)
F_CHOICES = [4, 8, 16]
K_CHOICES = [3, 5]
LR_CHOICES = [0.01, 0.001]
TUNE_EPOCHS = 10
FINAL_EPOCHS = 20
BATCH = 64
L2 = 1e-4
VAL_FRAC = 0.2  # last 20%


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(X_uint8):
    # (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (X_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0


def sliding_window_view(x, kernel_size):
    # x: (N, L) -> (N, L - K + 1, K)
    N, L = x.shape
    K = kernel_size
    out_L = L - K + 1
    strides = (x.strides[0], x.strides[1], x.strides[1])
    return np.lib.stride_tricks.as_strided(x, shape=(N, out_L, K), strides=strides)


class CNN:
    def __init__(self, F, K, lr):
        self.F, self.K, self.lr = F, K, lr
        # conv weights: (F, K), biases: (F,)
        self.W1 = (RNG.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
        self.b1 = np.zeros(F, np.float32)
        # fc weights: (F, 2), biases: (2,)
        self.W2 = (RNG.uniform(-1, 1, (F, 2)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.b2 = np.zeros(2, np.float32)
        # Adam state
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        # x: (N, 64) float32 dequantized
        # conv valid
        x_win = sliding_window_view(x, self.K)  # (N, L_out, K)
        # conv: (N, L_out, K) @ (F, K)^T -> (N, L_out, F)
        conv = np.einsum('nlk,fk->nlf', x_win, self.W1) + self.b1  # (N, L_out, F)
        relu = np.maximum(conv, 0)
        # global max pool over L_out
        pooled = relu.max(axis=1)  # (N, F)
        logits = pooled @ self.W2 + self.b2  # (N, 2)
        return logits, pooled, relu, conv, x_win

    def backward(self, x, y, logits, pooled, relu, conv, x_win):
        N = x.shape[0]
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N  # (N, 2)
        # fc gradients
        grad_W2 = pooled.T @ probs + L2 * self.W2  # (F, 2)
        grad_b2 = probs.sum(axis=0)  # (2,)
        # pooled gradient
        grad_pooled = probs @ self.W2.T  # (N, F)
        # max pool gradient: route to max positions
        grad_relu = np.zeros_like(relu)
        max_idx = relu.argmax(axis=1)  # (N, F)
        for n in range(N):
            for f in range(self.F):
                grad_relu[n, max_idx[n, f], f] = grad_pooled[n, f]
        # ReLU gradient
        grad_conv = grad_relu * (conv > 0)
        # conv gradients
        # grad_W1: (F, K) = sum_n sum_l grad_conv[n, l, f] * x_win[n, l, :]
        grad_W1 = np.einsum('nlf,nlk->fk', grad_conv, x_win) + L2 * self.W1
        grad_b1 = grad_conv.sum(axis=(0, 1))  # (F,)
        return [grad_W1, grad_b1, grad_W2, grad_b2]

    def update(self, grads):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * gr
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (gr * gr)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def accuracy(self, x, y):
        logits, _, _, _, _ = self.forward(x)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    def get_weights(self):
        return self.W1, self.b1, self.W2, self.b2


def train_eval(model, X_tr, y_tr, X_val, y_val, epochs):
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, relu, conv, x_win = model.forward(xb)
            grads = model.backward(xb, yb, logits, pooled, relu, conv, x_win)
            model.update(grads)
    return model.accuracy(X_val, y_val)


def main():
    card = json.load(open(sys.argv[1]))
    X_uint8 = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X_uint8.shape[1] == 64
    X = dequantize(X_uint8)

    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    tr_size = n - val_size
    X_tr, X_val = X[:tr_size], X[tr_size:]
    y_tr, y_val = y[:tr_size], y[tr_size:]

    best_acc, best_cfg, best_model = -1, None, None
    for F in F_CHOICES:
        for K in K_CHOICES:
            for lr in LR_CHOICES:
                model = CNN(F, K, lr)
                acc = train_eval(model, X_tr, y_tr, X_val, y_val, TUNE_EPOCHS)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (F, K, lr)
                    best_model = model

    # Retrain best config on all data
    F, K, lr = best_cfg
    final_model = CNN(F, K, lr)
    # Train on all data for more epochs (no validation needed)
    n_all = X.shape[0]
    for _ in range(FINAL_EPOCHS):
        order = RNG.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu, conv, x_win = final_model.forward(xb)
            grads = final_model.backward(xb, yb, logits, pooled, relu, conv, x_win)
            final_model.update(grads)

    W1, b1, W2, b2 = final_model.get_weights()
    # Write weights.bin
    # Magic: 0x434E4E31 ('CNN1')
    # int32: magic, F, K, input_len (64), num_classes (2)
    # float32: W1[F, K], b1[F], W2[F, 2], b2[2]
    header = struct.pack("<5i", 0x434E4E31, F, K, 64, 2)
    body = (W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte class (0/1).
 * Weights format: magic(0x434E4E31), F, K, L=64, C=2; then float32 W1[F][K], b1[F], W2[F][2], b2[2].
 * Dequantize: x = (byte/255.0)*8.0 - 4.0. Conv valid, ReLU, global max pool, linear, argmax. */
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
    int F = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (L != 64 || C != 2 || F <= 0 || K <= 0 || K > L) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L_out = L - K + 1;

    float *conv_out = malloc(sizeof(float) * F * L_out);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Dequantize and compute convolution
        for (int f = 0; f < F; f++) {
            float max_val = -INFINITY;
            for (int t = 0; t < L_out; t++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    // dequantize on the fly
                    float sample = (xi[t + kk] / 255.0f) * 8.0f - 4.0f;
                    sum += sample * W1[(long)f * K + kk];
                }
                // ReLU
                if (sum < 0) sum = 0;
                conv_out[(long)f * L_out + t] = sum;
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W2[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```