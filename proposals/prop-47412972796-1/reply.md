```hypothesis
We propose a "label-cnn" family: a character-level CNN with multiple filter widths (3,5,7) that learns hierarchical n-gram features via convolution and max-pooling. By capturing variable-length local patterns and combining them non-linearly, it can outperform fixed-order n-gram models like Kneser-Ney while maintaining fast inference. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys, time

import numpy as np

# Fixed hyperparameters (tuned on tuning split)
EMBED_DIM = 32
FILTER_SIZES = [3, 5, 7]
NUM_FILTERS = 64          # per filter size
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS_GRID = 5           # for grid search
EPOCHS_FULL = 30          # final training
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN:
    def __init__(self, d, E, filter_sizes, num_filters, C, rng):
        self.d, self.E, self.filter_sizes, self.num_filters, self.C = d, E, filter_sizes, num_filters, C
        self.total_filters = len(filter_sizes) * num_filters
        # Embedding: 256 x E
        self.emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        # Conv weights and biases per filter size
        self.W_conv = []
        self.b_conv = []
        for k in filter_sizes:
            fan_in = E * k
            W = (rng.uniform(-1, 1, (num_filters, E, k)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
            b = np.zeros(num_filters, np.float32)
            self.W_conv.append(W)
            self.b_conv.append(b)
        # Output layer
        self.W_out = (rng.uniform(-1, 1, (self.total_filters, C)) * math.sqrt(6.0 / self.total_filters)).astype(np.float32)
        self.b_out = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.emb] + [p for pair in zip(self.W_conv, self.b_conv) for p in pair] + [self.W_out, self.b_out]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        """X: (N, d) uint8. Returns logits (N, C) and cache for backward."""
        N = X.shape[0]
        # Embedding lookup
        emb_seq = self.emb[X]                     # (N, d, E)
        conv_outs = []
        pool_idxs = []
        for fs_idx, k in enumerate(self.filter_sizes):
            W = self.W_conv[fs_idx].reshape(self.num_filters, -1)  # (F, E*k)
            b = self.b_conv[fs_idx]
            L = self.d - k + 1
            # im2col: (N, L, E*k)
            cols = np.lib.stride_tricks.sliding_window_view(emb_seq, (k, self.E), axis=(1,2)).reshape(N, L, -1)
            # Convolution: (N, L, F)
            out = cols @ W.T + b
            # ReLU
            out = np.maximum(out, 0)
            # Max pool over time
            idx = out.argmax(axis=1)              # (N, F)
            pooled = out[np.arange(N)[:, None], idx, np.arange(self.num_filters)]
            conv_outs.append(out)
            pool_idxs.append(idx)
        # Concatenate pooled features
        pooled_all = np.concatenate([pooled for pooled in pool_idxs], axis=1)  # wrong! pool_idxs are indices, need pooled values
        # Actually we need the pooled values, not indices. Let's fix:
        pooled_vals = []
        for fs_idx, k in enumerate(self.filter_sizes):
            out = conv_outs[fs_idx]
            idx = out.argmax(axis=1)
            pooled = out[np.arange(N)[:, None], idx, np.arange(self.num_filters)]
            pooled_vals.append(pooled)
        pooled_all = np.concatenate(pooled_vals, axis=1)  # (N, total_filters)
        # Output layer
        logits = pooled_all @ self.W_out + self.b_out
        cache = (X, emb_seq, conv_outs, pool_idxs, pooled_vals, pooled_all)
        return logits, cache

    def loss_grad(self, logits, y):
        """Cross-entropy loss and gradient w.r.t logits."""
        N = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N
        return loss, dlogits

    def backward(self, cache, dlogits):
        """Compute gradients for all parameters."""
        X, emb_seq, conv_outs, pool_idxs, pooled_vals, pooled_all = cache
        N = X.shape[0]
        # Output layer gradients
        dW_out = pooled_all.T @ dlogits
        db_out = dlogits.sum(axis=0)
        dpooled_all = dlogits @ self.W_out.T  # (N, total_filters)
        # Split dpooled_all per filter size
        dpooled_split = np.split(dpooled_all, len(self.filter_sizes), axis=1)
        # Gradients for conv layers
        dW_conv = [np.zeros_like(W) for W in self.W_conv]
        db_conv = [np.zeros_like(b) for b in self.b_conv]
        demb_seq = np.zeros_like(emb_seq)
        for fs_idx, k in enumerate(self.filter_sizes):
            dpooled = dpooled_split[fs_idx]          # (N, F)
            out = conv_outs[fs_idx]                  # (N, L, F)
            idx = pool_idxs[fs_idx]                  # (N, F)
            # Backprop through max pooling
            dconv = np.zeros_like(out)
            dconv[np.arange(N)[:, None], idx, np.arange(self.num_filters)] = dpooled
            # Backprop through ReLU
            dconv *= (out > 0)
            # Backprop through convolution
            W = self.W_conv[fs_idx].reshape(self.num_filters, -1)  # (F, E*k)
            L = self.d - k + 1
            for i in range(L):
                window = emb_seq[:, i:i+k, :].reshape(N, -1)       # (N, E*k)
                dW_conv[fs_idx] += dconv[:, i, :].T @ window
                db_conv[fs_idx] += dconv[:, i, :].sum(axis=0)
                demb_seq[:, i:i+k, :] += (dconv[:, i, :] @ W).reshape(N, k, self.E)
        # Embedding gradients
        demb = np.zeros_like(self.emb)
        for j in range(self.d):
            np.add.at(demb, X[:, j], demb_seq[:, j, :])
        # Collect gradients in same order as params
        grads = [demb]
        for fs_idx in range(len(self.filter_sizes)):
            grads.append(dW_conv[fs_idx])
            grads.append(db_conv[fs_idx])
        grads.append(dW_out)
        grads.append(db_out)
        return grads

    def adam_step(self, grads, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g + L2 * p  # L2 regularization
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X):
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def save(self, path):
        # Header: magic, d, E, num_filter_sizes, num_filters, filter_sizes..., total_filters, C
        header = struct.pack(
            "<iiiiiiiii",
            0x434E4E31,  # 'CNN1'
            self.d, self.E, len(self.filter_sizes), self.num_filters,
            self.filter_sizes[0], self.filter_sizes[1], self.filter_sizes[2],
            self.total_filters, self.C
        )
        with open(path, "wb") as f:
            f.write(header)
            f.write(self.emb.astype("<f4").tobytes())
            for fs_idx in range(len(self.filter_sizes)):
                f.write(self.W_conv[fs_idx].astype("<f4").tobytes())
                f.write(self.b_conv[fs_idx].astype("<f4").tobytes())
            f.write(self.W_out.astype("<f4").tobytes())
            f.write(self.b_out.astype("<f4").tobytes())

def evaluate(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # Grid search (only one config here, but structure allows multiple)
    configs = [
        (EMBED_DIM, FILTER_SIZES, NUM_FILTERS),
    ]
    best_acc = -1
    best_model = None
    for E, fs, nf in configs:
        model = CNN(d, E, fs, nf, C, rng)
        # Train on train split for a few epochs
        for epoch in range(EPOCHS_GRID):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH):
                idx = order[s:s+BATCH]
                logits, cache = model.forward(X_train[idx])
                loss, dlogits = model.loss_grad(logits, y_train[idx])
                grads = model.backward(cache, dlogits)
                model.adam_step(grads)
        acc = evaluate(model, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_model = model
    # Retrain best model on full data
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    best_model = CNN(d, EMBED_DIM, FILTER_SIZES, NUM_FILTERS, C, rng)
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits, cache = best_model.forward(X[idx])
            loss, dlogits = best_model.loss_grad(logits, y[idx])
            grads = best_model.backward(cache, dlogits)
            best_model.adam_step(grads)
    best_model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index. */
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
    if (nw < 40 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], num_fs = hd[3], num_filters = hd[4];
    int filter_sizes[3] = {hd[5], hd[6], hd[7]};
    int total_filters = hd[8], C = hd[9];
    if (C < 1 || C > 256 || num_fs != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    // Expected weight size
    long expected = 40
        + 4L * 256 * E
        + 4L * num_filters * E * (filter_sizes[0] + filter_sizes[1] + filter_sizes[2])
        + 4L * num_filters * 3
        + 4L * total_filters * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 10);
    const float *emb = p; p += 256 * E;
    const float *W_conv[3], *b_conv[3];
    for (int fs = 0; fs < 3; fs++) {
        W_conv[fs] = p; p += num_filters * E * filter_sizes[fs];
        b_conv[fs] = p; p += num_filters;
    }
    const float *W_out = p; p += total_filters * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - filter_sizes[0] + 1) * num_filters * sizeof(float)); // max L
    float *pooled = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(emb_seq + j * E, e, E * sizeof(float));
        }
        // Convolution + max pooling per filter size
        int pool_idx = 0;
        for (int fs = 0; fs < 3; fs++) {
            int ksz = filter_sizes[fs];
            int L = d - ksz + 1;
            const float *W = W_conv[fs];
            const float *b = b_conv[fs];
            for (int f = 0; f < num_filters; f++) {
                float max_val = -1e30f;
                for (int t = 0; t < L; t++) {
                    float sum = b[f];
                    for (int u = 0; u < ksz; u++) {
                        const float *w = W + f * E * ksz + u * E;
                        const float *e = emb_seq + (t + u) * E;
                        for (int v = 0; v < E; v++) sum += e[v] * w[v];
                    }
                    if (sum > max_val) max_val = sum;
                }
                pooled[pool_idx++] = max_val > 0 ? max_val : 0; // ReLU
            }
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < total_filters; f++) sum += pooled[f] * W_out[f * C + c];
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