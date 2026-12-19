```hypothesis
Family: label-cnn1d – a tiny 1D convolutional net with byte embeddings.  
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture; a width-3 kernel over learned embeddings detects them with few parameters.  
Failure signal: dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256→E) → Conv1D(K filters, kernel S, valid pad, ReLU)
→ GlobalAvgPool → Dense(C=2). Hyperparameters tuned on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = {
    "lr": [1e-3, 3e-3],
    "E": [4, 8],
    "K": [8, 16],
    "S": [3, 5],
}
SEED = 1
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 50
L2 = 1e-4
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Model:
    def __init__(self, E, K, S, C, rng):
        self.E, self.K, self.S, self.C = E, K, S, C
        # Xavier init
        self.emb = rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E))
        self.conv_w = rng.uniform(-1, 1, (K, S, E)).astype(np.float32) * math.sqrt(6.0 / (S * E))
        self.conv_b = np.zeros(K, np.float32)
        self.dense_w = rng.uniform(-1, 1, (K, C)).astype(np.float32) * math.sqrt(6.0 / K)
        self.dense_b = np.zeros(C, np.float32)

    def forward(self, X):  # X: (N, 64) uint8
        N, L = X.shape
        # Embed
        emb_seq = self.emb[X]  # (N, L, E)
        # Conv1D valid
        L_out = L - self.S + 1
        conv_out = np.zeros((N, L_out, self.K), np.float32)
        for k in range(self.K):
            for s in range(self.S):
                conv_out[:, :, k] += emb_seq[:, s:s+L_out, :] @ self.conv_w[k, s, :]
        conv_out += self.conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # GlobalAvgPool
        pooled = conv_out.mean(axis=1)  # (N, K)
        # Dense
        logits = pooled @ self.dense_w + self.dense_b  # (N, C)
        return logits, pooled, conv_out, emb_seq

    def loss_grad(self, logits, y):
        N = logits.shape[0]
        # Softmax cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        grad_logits = probs / N
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        return loss, grad_logits

    def backward(self, grad_logits, pooled, conv_out, emb_seq, X, lr, t, state):
        N = X.shape[0]
        L_out = conv_out.shape[1]
        # Dense grad
        grad_dense_w = pooled.T @ grad_logits + L2 * self.dense_w
        grad_dense_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ self.dense_w.T  # (N, K)

        # Pooling grad (average)
        grad_conv_out = grad_pooled[:, None, :] / L_out  # (N, L_out, K)
        # ReLU grad
        grad_conv_out[conv_out <= 0] = 0.0

        # Conv grad
        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = grad_conv_out.sum(axis=(0, 1))
        grad_emb_seq = np.zeros_like(emb_seq)
        for k in range(self.K):
            for s in range(self.S):
                # grad_conv_w[k, s] = emb_seq[:, s:s+L_out].T @ grad_conv_out[:, :, k]
                grad_conv_w[k, s] = emb_seq[:, s:s+L_out].transpose(0, 2, 1) @ grad_conv_out[:, :, k]
                grad_conv_w[k, s] += L2 * self.conv_w[k, s]
                # grad_emb_seq[:, s:s+L_out] += grad_conv_out[:, :, k][:, :, None] @ self.conv_w[k, s][None, :]
                grad_emb_seq[:, s:s+L_out] += grad_conv_out[:, :, k, None] @ self.conv_w[k, s][None, :]

        # Embedding grad (scatter-add)
        grad_emb = np.zeros_like(self.emb)
        np.add.at(grad_emb, X, grad_emb_seq)

        # Adam update
        params = [self.emb, self.conv_w, self.conv_b, self.dense_w, self.dense_b]
        grads = [grad_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def evaluate(model, X, y):
    logits, *_ = model.forward(X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, E, K, S, lr, rng):
    C = 2
    model = Model(E, K, S, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [model.emb, model.conv_w, model.conv_b, model.dense_w, model.dense_b]]
    n = X_tr.shape[0]
    t = 0
    best_acc = 0.0
    for epoch in range(EPOCHS_TUNE):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out, emb_seq = model.forward(Xb)
            loss, grad_logits = model.loss_grad(logits, yb)
            t += 1
            model.backward(grad_logits, pooled, conv_out, emb_seq, Xb, lr, t, state)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
    return model, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_model = None
    best_acc = -1.0
    best_hp = None

    # Grid search
    for lr in GRID["lr"]:
        for E in GRID["E"]:
            for K in GRID["K"]:
                for S in GRID["S"]:
                    if S > 64:
                        continue
                    model, acc = train_model(X_tr, y_tr, X_val, y_val, E, K, S, lr, rng)
                    if acc > best_acc:
                        best_acc = acc
                        best_model = model
                        best_hp = (E, K, S, lr)

    # Retrain on full data with best hyperparameters
    E, K, S, lr = best_hp
    rng_full = np.random.default_rng(SEED)
    model = Model(E, K, S, 2, rng_full)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [model.emb, model.conv_w, model.conv_b, model.dense_w, model.dense_b]]
    t = 0
    for epoch in range(EPOCHS_FULL):
        order = rng_full.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, emb_seq = model.forward(Xb)
            loss, grad_logits = model.loss_grad(logits, yb)
            t += 1
            model.backward(grad_logits, pooled, conv_out, emb_seq, Xb, lr, t, state)

    # Save weights
    # Format: magic, d, E, K, S, C (all int32)
    # Then float32 arrays: emb[256*E], conv_w[K*S*E], conv_b[K], dense_w[K*C], dense_b[C]
    d = card["input"]["bytes"]
    C = card["classes"]
    header = struct.pack("<6i", MAGIC, d, E, K, S, C)
    blob = header
    blob += model.emb.astype("<f4").tobytes()
    blob += model.conv_w.astype("<f4").tobytes()
    blob += model.conv_b.astype("<f4").tobytes()
    blob += model.dense_w.astype("<f4").tobytes()
    blob += model.dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    int d = hd[1], E = hd[2], K = hd[3], S = hd[4], C = hd[5];
    if (C != 2 || d != 64 || S > d || E <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 24
        + 4L * (256 * E + K * S * E + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + K * S * E;
    const float *dense_w = conv_b + K;
    const float *dense_b = dense_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    int L_out = d - S + 1;
    float *conv_out = (float *)malloc(K * L_out * sizeof(float));
    float *pooled = (float *)malloc(K * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed and convolve in one pass: for each filter and each output position
        for (int filt = 0; filt < K; filt++) {
            for (int t = 0; t < L_out; t++) {
                float sum = conv_b[filt];
                for (int s = 0; s < S; s++) {
                    unsigned char byte_val = xi[t + s];
                    const float *emb_vec = emb + byte_val * E;
                    const float *w_vec = conv_w + (filt * S + s) * E;
                    for (int e = 0; e < E; e++) {
                        sum += emb_vec[e] * w_vec[e];
                    }
                }
                conv_out[filt * L_out + t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int filt = 0; filt < K; filt++) {
            float sum = 0.0f;
            for (int t = 0; t < L_out; t++) sum += conv_out[filt * L_out + t];
            pooled[filt] = sum / L_out;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int filt = 0; filt < K; filt++) {
                sum += pooled[filt] * dense_w[filt * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pooled);
    free(logits);
    return 0;
}
```