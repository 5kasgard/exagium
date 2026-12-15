```hypothesis
We propose a "label-cnn" family: a small 1D convolutional network over learned byte embeddings. The 16‑byte context is short enough that local n‑gram patterns dominate, which convolutions capture efficiently while learning distributed representations that generalize better than explicit n‑gram counts. The model uses an embedding layer (256×E), a single 1D convolution (kernel 3, F filters, ReLU), global max‑pooling, and a linear classifier to 65 classes. Hyperparameters (E, F, learning rate) are chosen on the last 20% tuning split, then the model is trained on all data with Adam. If dev accuracy does not exceed 0.5157 (the Kneser‑Ney baseline), the hypothesis is falsified.
```

```python
"""label-cnn: 1D CNN over byte embeddings for next-character prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters (will be tuned on the last 20% of train.in)
SEED = 1
BATCH = 64
MAX_EPOCHS_GRID = 8   # epochs for grid search
MAX_EPOCHS_FULL = 30  # epochs for final training on all data
LR_GRID = [1e-3, 3e-3]
EMBED_GRID = [16, 32]
FILTER_GRID = [32, 64]
KERNEL = 3
PADDING = 1
L2 = 1e-5
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN:
    def __init__(self, d, C, E, F, rng):
        self.d, self.C, self.E, self.F = d, C, E, F
        # embed: (256, E)
        self.embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
        # conv_w: (F, E, K), conv_b: (F,)
        fan_in = E * KERNEL
        self.conv_w = (rng.uniform(-1, 1, (F, E, KERNEL)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        self.conv_b = np.zeros(F, np.float32)
        # fc_w: (F, C), fc_b: (C,)
        self.fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.fc_b = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.embed, self.conv_w, self.conv_b, self.fc_w, self.fc_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X, train=True):
        # X: (N, d) uint8
        N = X.shape[0]
        # Embedding lookup
        emb = self.embed[X]                 # (N, d, E)
        # Pad for convolution (padding=1 on both sides)
        pad = np.zeros((N, self.d + 2, self.E), np.float32)
        pad[:, 1:-1, :] = emb
        # im2col: (N, d, E*K)
        col = np.lib.stride_tricks.sliding_window_view(pad, (KERNEL, self.E), axis=(1,2))
        col = col.reshape(N, self.d, -1)    # (N, d, E*K)
        # Convolution: (N, d, F)
        conv_out = col @ self.conv_w.reshape(self.F, -1).T + self.conv_b  # (N, d, F)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time: (N, F)
        pooled = relu_out.max(axis=1)
        # Linear
        logits = pooled @ self.fc_w.T + self.fc_b  # (N, C)
        if train:
            self.cache = (X, emb, col, conv_out, relu_out, pooled)
        return logits

    def backward(self, y, logits, lr):
        N = y.shape[0]
        X, emb, col, conv_out, relu_out, pooled = self.cache
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N  # (N, C)
        # fc gradients
        grad_fc_w = probs.T @ pooled + L2 * self.fc_w
        grad_fc_b = probs.sum(axis=0)
        # pooled gradient
        grad_pooled = probs @ self.fc_w  # (N, F)
        # max pool gradient: route to max positions
        grad_relu = np.zeros_like(relu_out)
        max_idx = relu_out.argmax(axis=1)  # (N, F)
        for i in range(N):
            grad_relu[i, max_idx[i], np.arange(self.F)] = grad_pooled[i]
        # ReLU gradient
        grad_conv = grad_relu * (conv_out > 0)
        # conv gradients
        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        # im2col gradient
        grad_col = grad_conv @ self.conv_w.reshape(self.F, -1)  # (N, d, E*K)
        grad_conv_w = (grad_conv.reshape(-1, self.F).T @ col.reshape(-1, self.E*KERNEL)).reshape(self.F, self.E, KERNEL)
        grad_conv_w += L2 * self.conv_w
        # embedding gradient
        grad_emb = np.zeros_like(self.embed)
        grad_pad = grad_col.reshape(N, self.d, KERNEL, self.E)
        # accumulate into padded positions
        for k in range(KERNEL):
            np.add.at(grad_emb, X[:, k:k+self.d].ravel(), grad_pad[:, :, k, :].reshape(-1, self.E))
        # Adam update
        grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
        self.t += 1
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            self.m[i] = ADAM_BETA1 * self.m[i] + (1 - ADAM_BETA1) * gr
            self.v[i] = ADAM_BETA2 * self.v[i] + (1 - ADAM_BETA2) * (gr * gr)
            m_hat = self.m[i] / (1 - ADAM_BETA1 ** self.t)
            v_hat = self.v[i] / (1 - ADAM_BETA2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    def predict(self, X):
        logits = self.forward(X, train=False)
        return logits.argmax(axis=1)

    def save(self, path):
        # Magic: 0x434E4E31 ("CNN1")
        header = struct.pack("<6i", 0x434E4E31, self.d, self.E, self.F, self.C, KERNEL)
        blob = header
        for p in self.params:
            blob += p.astype("<f4").tobytes()
        open(path, "wb").write(blob)

def accuracy(model, X, y):
    return (model.predict(X) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_model = -1, None, None
    for E in EMBED_GRID:
        for F in FILTER_GRID:
            for lr in LR_GRID:
                model = CNN(d, C, E, F, rng)
                # Train on training split
                for epoch in range(MAX_EPOCHS_GRID):
                    order = rng.permutation(len(X_tr))
                    for s in range(0, len(X_tr), BATCH):
                        idx = order[s:s+BATCH]
                        model.forward(X_tr[idx])
                        model.backward(y_tr[idx], model.cache[-1], lr)
                acc = accuracy(model, X_tune, y_tune)
                if acc > best_acc:
                    best_acc, best_cfg, best_model = acc, (E, F, lr), model
    # Retrain best config on all data
    E, F, lr = best_cfg
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_model = CNN(d, C, E, F, rng)
    for epoch in range(MAX_EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            final_model.forward(X_all[idx])
            final_model.backward(y_all[idx], final_model.cache[-1], lr)
    final_model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4], K = hd[5];
    if (d != 16 || C != 65 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24
        + 256 * E * 4
        + F * E * K * 4
        + F * 4
        + F * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(wb + 24);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(d * E * sizeof(float));
    float *col_buf = malloc(d * E * K * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(emb_buf + t * E, e, E * sizeof(float));
        }

        // Pad (padding=1) and im2col
        // pad shape (d+2, E) -> we'll simulate by indexing
        for (int t = 0; t < d; t++) {
            for (int kk = 0; kk < K; kk++) {
                int pt = t + kk; // 0..d+1
                float *dst = col_buf + (t * K + kk) * E;
                if (pt == 0 || pt == d + 1) {
                    memset(dst, 0, E * sizeof(float));
                } else {
                    memcpy(dst, emb_buf + (pt - 1) * E, E * sizeof(float));
                }
            }
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                const float *col = col_buf + t * E * K;
                for (int kk = 0; kk < E * K; kk++) sum += col[kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```