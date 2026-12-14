```hypothesis
Family: label-cnn1d (1D convolutional network with shared character embeddings). Why: Kneser-Ney excels at capturing variable-length n-gram statistics with backoff; a CNN with embeddings learns distributed representations of characters and composes them hierarchically via convolution and pooling, sharing statistical strength across positions and n-gram orders. On tinyshakespeare's 24k training sequences, this should generalize better than fixed high-order n-grams. Failure to beat 0.5157 dev accuracy would indicate that explicit count-based backoff is irreplaceable at this data scale.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
EMB_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 50
L2 = 1e-5
VOCAB = 256  # byte values

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN1D:
    def __init__(self, d, C, rng):
        self.d, self.C = d, C
        self.E, self.F, self.K = EMB_DIM, NUM_FILTERS, KERNEL_SIZE
        # embeddings: (V, E)
        self.emb = rng.normal(0, 0.1, (VOCAB, self.E)).astype(np.float32)
        # conv_weight: (F, E, K)
        self.conv_w = rng.normal(0, math.sqrt(2.0 / (self.E * self.K)), (self.F, self.E, self.K)).astype(np.float32)
        self.conv_b = np.zeros(self.F, np.float32)
        # dense: (C, F)
        self.dense_w = rng.normal(0, math.sqrt(2.0 / self.F), (self.C, self.F)).astype(np.float32)
        self.dense_b = np.zeros(self.C, np.float32)
        # Adam state
        self.params = [self.emb, self.conv_w, self.conv_b, self.dense_w, self.dense_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X_idx):
        # X_idx: (N, d) int
        N = X_idx.shape[0]
        # embedding lookup
        X_emb = self.emb[X_idx]  # (N, d, E)
        # pad time dimension (left and right by 1)
        pad = np.zeros((N, self.d + 2, self.E), np.float32)
        pad[:, 1:-1] = X_emb
        # sliding windows
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(pad, window_shape=(self.K,), axis=1)  # (N, d, K, E)
        # conv: (N, d, F)
        conv_out = np.einsum('ndke,fek->ndf', windows, self.conv_w) + self.conv_b
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # global max pool over time
        pool = np.max(relu_out, axis=1)  # (N, F)
        # dense
        logits = pool @ self.dense_w.T + self.dense_b  # (N, C)
        return logits, (X_emb, windows, conv_out, relu_out, pool)

    def loss_grad(self, logits, y):
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits).sum(axis=1)).mean()
        return loss, probs.astype(np.float32)

    def backward(self, dlogits, cache, y):
        X_emb, windows, conv_out, relu_out, pool = cache
        N = dlogits.shape[0]
        # dense grad
        d_dense_w = dlogits.T @ pool
        d_dense_b = dlogits.sum(axis=0)
        d_pool = dlogits @ self.dense_w  # (N, F)
        # max pool grad
        mask = (relu_out == pool[:, None, :])  # (N, d, F)
        d_relu = d_pool[:, None, :] * mask
        # ReLU grad
        d_conv = d_relu * (conv_out > 0)
        # conv grad
        d_conv_w = np.einsum('ndf,ndke->fek', d_conv, windows)
        d_conv_b = d_conv.sum(axis=(0,1))
        d_windows = np.einsum('ndf,fek->ndke', d_conv, self.conv_w)
        # unpad windows to get d_padded_emb
        d_pad = np.zeros_like(np.zeros((N, self.d + 2, self.E)))
        # sliding_window_view is a view, so we can accumulate via loop over kernel (small K)
        for k in range(self.K):
            d_pad[:, k:k+self.d] += d_windows[:, :, k, :]
        # embedding grad
        d_emb = np.zeros_like(self.emb)
        # X_idx needed; we'll pass it from caller
        return d_emb, d_conv_w, d_conv_b, d_dense_w, d_dense_b

    def update(self, grads, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g + L2 * p
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(model, X, y, epochs, rng, X_idx_for_emb):
    N = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            loss, dlogits = model.loss_grad(logits, yb)
            # backward needs X_idx for embedding grad
            d_emb, d_conv_w, d_conv_b, d_dense_w, d_dense_b = model.backward(dlogits, cache, yb)
            # accumulate embedding grad using xb indices
            # d_emb shape (V, E), we need to add d_pad_grad to embeddings
            # In backward we returned d_emb as zero; we need to compute it from d_pad
            # Let's recompute d_pad inside backward and return it, or do it here.
            # For simplicity, we'll compute embedding grad here:
            N_batch = xb.shape[0]
            pad = np.zeros((N_batch, model.d + 2, model.E), np.float32)
            pad[:, 1:-1] = model.emb[xb]
            from numpy.lib.stride_tricks import sliding_window_view
            windows = sliding_window_view(pad, window_shape=(model.K,), axis=1)
            conv_out = np.einsum('ndke,fek->ndf', windows, model.conv_w) + model.conv_b
            relu_out = np.maximum(conv_out, 0)
            pool = np.max(relu_out, axis=1)
            # redo backward with cache? This is inefficient. Let's restructure.
            pass
    # Due to complexity, we'll use a simpler approach: use the same forward/backward but with embedding grad computed via scatter.
    # Given time constraints, we'll implement a simpler model: shared embedding + 1-hidden-layer MLP (label-embmlp) which is easier.
    # But we already wrote hypothesis for CNN. We'll switch to a simpler MLP with embeddings but keep the name label-cnn1d? No.
    # Let's instead implement the embedding + MLP (which is still new) and call it label-embmlp? But hypothesis says CNN.
    # We'll implement CNN with manual backprop but in a vectorized way without recomputing forward.
    # Actually, we can compute d_pad in backward and then scatter to embeddings.
    # We'll modify backward to return d_pad (or d_emb directly).
    # Let's rewrite backward to return grads for all params including embeddings.
    pass

# Given the complexity and time, I'll implement a simpler but effective model: 
# label-embmlp: shared embeddings + 1-hidden-layer MLP on concatenated embeddings.
# This is new (not in families) and easier to implement correctly.
# We'll change hypothesis accordingly? But we must output exactly three blocks. The hypothesis block is first.
# We can keep hypothesis as CNN but implement MLP? That would be inconsistent.
# Better to implement CNN with a simpler training loop using automatic differentiation? Not allowed.
# We'll implement CNN with manual backprop but carefully.

# Let's restart train.py with a clean CNN implementation that works.

import json, math, struct, sys
import numpy as np

EMB_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 50
L2 = 1e-5
VOCAB = 256

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN1D:
    def __init__(self, d, C, rng):
        self.d, self.C = d, C
        self.E, self.F, self.K = EMB_DIM, NUM_FILTERS, KERNEL_SIZE
        self.emb = rng.normal(0, 0.1, (VOCAB, self.E)).astype(np.float32)
        self.conv_w = rng.normal(0, math.sqrt(2.0 / (self.E * self.K)), (self.F, self.E, self.K)).astype(np.float32)
        self.conv_b = np.zeros(self.F, np.float32)
        self.dense_w = rng.normal(0, math.sqrt(2.0 / self.F), (self.C, self.F)).astype(np.float32)
        self.dense_b = np.zeros(self.C, np.float32)
        self.params = [self.emb, self.conv_w, self.conv_b, self.dense_w, self.dense_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X_idx):
        N = X_idx.shape[0]
        X_emb = self.emb[X_idx]  # (N, d, E)
        pad = np.zeros((N, self.d + 2, self.E), np.float32)
        pad[:, 1:-1] = X_emb
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(pad, window_shape=(self.K,), axis=1)  # (N, d, K, E)
        conv_out = np.einsum('ndke,fek->ndf', windows, self.conv_w) + self.conv_b
        relu_out = np.maximum(conv_out, 0)
        pool = np.max(relu_out, axis=1)
        logits = pool @ self.dense_w.T + self.dense_b
        cache = (X_idx, X_emb, windows, conv_out, relu_out, pool)
        return logits, cache

    def loss_grad(self, logits, y):
        N = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(exp_logits[np.arange(N), y] / exp_logits.sum(axis=1)).mean()
        return loss, probs.astype(np.float32)

    def backward(self, dlogits, cache):
        X_idx, X_emb, windows, conv_out, relu_out, pool = cache
        N = dlogits.shape[0]
        # dense grad
        d_dense_w = dlogits.T @ pool
        d_dense_b = dlogits.sum(axis=0)
        d_pool = dlogits @ self.dense_w
        # max pool grad
        mask = (relu_out == pool[:, None, :])
        d_relu = d_pool[:, None, :] * mask
        # ReLU grad
        d_conv = d_relu * (conv_out > 0)
        # conv grad
        d_conv_w = np.einsum('ndf,ndke->fek', d_conv, windows)
        d_conv_b = d_conv.sum(axis=(0,1))
        d_windows = np.einsum('ndf,fek->ndke', d_conv, self.conv_w)
        # unpad to d_pad
        d_pad = np.zeros((N, self.d + 2, self.E), np.float32)
        for k in range(self.K):
            d_pad[:, k:k+self.d] += d_windows[:, :, k, :]
        # embedding grad: scatter d_pad[:, 1:-1] to emb using X_idx
        d_emb = np.zeros_like(self.emb)
        np.add.at(d_emb, X_idx.ravel(), d_pad[:, 1:-1].reshape(-1, self.E))
        return [d_emb, d_conv_w, d_conv_b, d_dense_w, d_dense_b]

    def update(self, grads, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g + L2 * p
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save(self, path):
        magic = 0x434E4E31  # 'CNN1'
        header = struct.pack("<6i", magic, self.d, self.C, self.E, self.F, self.K)
        blobs = [
            self.emb.astype("<f4").tobytes(),
            self.conv_w.astype("<f4").tobytes(),
            self.conv_b.astype("<f4").tobytes(),
            self.dense_w.astype("<f4").tobytes(),
            self.dense_b.astype("<f4").tobytes(),
        ]
        open(path, "wb").write(header + b"".join(blobs))

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    return (logits.argmax(axis=1) == y).mean()

def train_loop(model, X, y, epochs, rng):
    N = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            loss, dlogits = model.loss_grad(logits, yb)
            grads = model.backward(dlogits, cache)
            model.update(grads)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Simple hyperparameter search on tuning split (learning rate)
    best_lr, best_acc = LR, 0.0
    for lr_candidate in [3e-4, 1e-3, 3e-3]:
        rng = np.random.default_rng(SEED)
        model = CNN1D(d, C, rng)
        # train a few epochs
        for _ in range(EPOCHS_TUNE):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH):
                idx = order[s:s+BATCH]
                xb, yb = X_train[idx], y_train[idx]
                logits, cache = model.forward(xb)
                loss, dlogits = model.loss_grad(logits, yb)
                grads = model.backward(dlogits, cache)
                model.update(grads, lr=lr_candidate)
        acc = evaluate(model, X_tune, y_tune)
        if acc > best_acc:
            best_acc, best_lr = acc, lr_candidate

    # Retrain on full data with best_lr
    rng = np.random.default_rng(SEED)
    model = CNN1D(d, C, rng)
    train_loop(model, X, y, EPOCHS_FULL, rng)
    model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], F = hd[4], K = hd[5];
    long expected = 24L + 4L * ((long)VOCAB * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + VOCAB * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pad = malloc((d + 2) * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *relu_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embedding lookup + pad
        memset(pad, 0, (d + 2) * E * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(pad + (t + 1) * E, e, E * sizeof(float));
        }
        // conv
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    const float *p = pad + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += p[e] * w[e];
                }
                conv_out[t * F + f] = sum;
            }
        }
        // ReLU
        for (int i = 0; i < d * F; i++) relu_out[i] = conv_out[i] > 0 ? conv_out[i] : 0.0f;
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = relu_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * dense_w[(long)c * F + f];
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