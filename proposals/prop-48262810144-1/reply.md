```hypothesis
Family: label-rnn, a small recurrent neural network with shared byte embeddings (256→H), a single tanh recurrent layer (H), and a linear output to 65 classes. It should capture sequential dependencies better than n-grams or feedforward nets on this 16-byte context task. If dev accuracy ≤ label-gbdt (0.3923) or inference cost exceeds label-linear (7360 Ir/item), the hypothesis fails.
```

```python
"""label-rnn: recurrent neural network for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Chooses hidden size H and learning rate on last 20% of train.in, then trains on all.
Exports weights: magic 0x524E4E31, d, H, C, V=256; float32 embed[V][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS_TUNE = 15
EPOCHS_FULL = 20
H_CHOICES = [32, 64, 128]
LR_CHOICES = [0.001, 0.003]
VOCAB = 256  # byte vocabulary


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, tune_frac=0.2):
    n = len(X)
    tune_size = int(n * tune_frac)
    return X[:-tune_size], y[:-tune_size], X[-tune_size:], y[-tune_size:]


def rnn_forward(embed, W_hh, b_h, W_hy, b_y, X_batch):
    """X_batch: (B, d) int32. Returns logits (B, C), hidden states (B, d+1, H) for BPTT."""
    B, d = X_batch.shape
    H = b_h.shape[0]
    C = b_y.shape[0]
    h = np.zeros((B, d + 1, H), dtype=np.float32)
    for t in range(d):
        x_t = X_batch[:, t]  # (B,)
        emb = embed[x_t]     # (B, H)
        # h_t = tanh(emb + h_{t-1} @ W_hh + b_h)
        h_t = emb + h[:, t] @ W_hh + b_h
        np.tanh(h_t, out=h_t)
        h[:, t + 1] = h_t
    logits = h[:, d] @ W_hy + b_y
    return logits, h


def rnn_backward(embed, W_hh, b_h, W_hy, b_y, X_batch, y_batch, h, logits):
    B, d = X_batch.shape
    H = b_h.shape[0]
    C = b_y.shape[0]
    # d_logits = softmax(logits) - one_hot(y)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y_batch] -= 1.0
    d_logits = probs / B  # (B, C)

    # gradients for output layer
    d_W_hy = h[:, d].T @ d_logits  # (H, C)
    d_b_y = d_logits.sum(axis=0)   # (C,)

    # backprop through time
    d_h_next = d_logits @ W_hy.T   # (B, H)
    d_embed = np.zeros_like(embed)
    d_W_hh = np.zeros_like(W_hh)
    d_b_h = np.zeros_like(b_h)

    for t in reversed(range(d)):
        h_t = h[:, t + 1]          # (B, H)
        h_prev = h[:, t]           # (B, H)
        # d_tanh = d_h_next * (1 - h_t^2)
        d_tanh = d_h_next * (1.0 - h_t * h_t)
        # accumulate embedding gradients
        x_t = X_batch[:, t]
        np.add.at(d_embed, x_t, d_tanh)
        # W_hh gradients: h_prev.T @ d_tanh
        d_W_hh += h_prev.T @ d_tanh
        d_b_h += d_tanh.sum(axis=0)
        # propagate to previous hidden
        d_h_next = d_tanh @ W_hh.T

    return d_embed, d_W_hh, d_b_h, d_W_hy, d_b_y


def adam_step(params, grads, states, t, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = states[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_model(X_tr, y_tr, X_te, y_te, H, lr, epochs, rng):
    d = X_tr.shape[1]
    C = len(np.unique(y_tr))
    # initialize
    embed = (rng.uniform(-1, 1, (VOCAB, H)) * math.sqrt(6.0 / VOCAB)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    params = [embed, W_hh, b_h, W_hy, b_y]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_tr = len(X_tr)
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_tr[idx]
            y_batch = y_tr[idx]
            logits, h = rnn_forward(embed, W_hh, b_h, W_hy, b_y, X_batch)
            grads = rnn_backward(embed, W_hh, b_h, W_hy, b_y, X_batch, y_batch, h, logits)
            t += 1
            adam_step(params, grads, states, t, lr)
    # evaluate
    logits_te, _ = rnn_forward(embed, W_hh, b_h, W_hy, b_y, X_te)
    preds = logits_te.argmax(axis=1)
    acc = (preds == y_te).mean()
    return params, acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load data
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    # split tune
    X_tr, y_tr, X_te, y_te = split_data(X, y, 0.2)

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_H = None
    best_lr = None

    for H in H_CHOICES:
        for lr in LR_CHOICES:
            params, acc = train_model(X_tr, y_tr, X_te, y_te, H, lr, EPOCHS_TUNE, rng)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_lr = lr
            print(f"tune H={H} lr={lr} acc={acc:.4f}", file=sys.stderr)

    print(f"best H={best_H} lr={best_lr} acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data
    full_params, _ = train_model(X, y, X, y, best_H, best_lr, EPOCHS_FULL, rng)
    embed, W_hh, b_h, W_hy, b_y = full_params

    # write weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, d, best_H, C, VOCAB)
    out = header
    out += embed.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (raw bytes). Output is one byte: predicted class index (0..C-1).
 * Weights format: int32 magic(0x524E4E31), d, H, C, V=256; float32 embed[V][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]. */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], V = hd[4];
    if (d <= 0 || H <= 0 || C <= 0 || C > 256 || V != 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)V * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W_hh = embed + (long)V * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = 0
        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < d; t++) {
            const float *e = embed + (long)xi[t] * H;
            // h_new = tanh(e + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b_h[j];
                for (int i_h = 0; i_h < H; i_h++) {
                    sum += h[i_h] * W_hh[(long)i_h * H + j];
                }
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) {
                sum += h[j] * W_hy[(long)j * C + c];
            }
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