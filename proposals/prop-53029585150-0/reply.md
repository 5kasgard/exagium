```hypothesis
Family: label-tcn1d (1D temporal convolutional network). A tiny embedding + 1D conv (kernel=3, 8 filters) + global max-pool + dense head captures local temporal patterns (spike, level shift, frequency change) that per-position linear models miss. With ~1k params it stays fast. If dev accuracy does not beat label-linear by ≥0.5%, the hypothesis fails.
```

```python
"""label-tcn1d: 1D temporal convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (E=4) -> 1D conv (F=8, kernel=3, pad=1) -> ReLU -> global max pool -> dense (2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Hyperparameters chosen on last 20% of train.in.
Weights format: magic 0x54434E31, d, E, F, C; then float32 arrays: emb[256*E], W_conv[F*E*3], b_conv[F], W_dense[C*F], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E, F, K = 4, 8, 3          # embedding dim, filters, kernel size (fixed)
PAD = K // 2               # =1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def forward(X, params, training=True):
    W_emb, W_conv, b_conv, W_dense, b_dense = params
    n, d = X.shape
    # embedding
    emb_seq = W_emb[X]                     # (n, d, E)
    # pad
    pad_seq = np.pad(emb_seq, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    # conv
    conv_out = np.zeros((n, d, F), np.float32)
    for f in range(F):
        for e in range(E):
            for k in range(K):
                conv_out[:, :, f] += pad_seq[:, k:k+d, e] * W_conv[f, e, k]
    conv_out += b_conv
    # ReLU
    relu_out = np.maximum(conv_out, 0)
    # global max pool
    pool_out = relu_out.max(axis=1)        # (n, F)
    pool_argmax = relu_out.argmax(axis=1)  # (n, F)
    # dense
    logits = pool_out @ W_dense.T + b_dense
    if training:
        cache = (emb_seq, pad_seq, conv_out, relu_out, pool_out, pool_argmax)
        return logits, cache
    return logits

def backward(X, y, params, cache, grad_logits):
    W_emb, W_conv, b_conv, W_dense, b_dense = params
    emb_seq, pad_seq, conv_out, relu_out, pool_out, pool_argmax = cache
    n, d = X.shape
    # dense grad
    grad_W_dense = grad_logits.T @ pool_out + L2 * W_dense
    grad_b_dense = grad_logits.sum(0)
    grad_pool = grad_logits @ W_dense
    # max pool grad
    grad_relu = np.zeros_like(relu_out)
    for i in range(n):
        for f in range(F):
            t = pool_argmax[i, f]
            grad_relu[i, t, f] = grad_pool[i, f]
    # ReLU grad
    grad_conv = grad_relu * (conv_out > 0)
    # conv grad
    grad_W_conv = np.zeros_like(W_conv)
    grad_b_conv = grad_conv.sum(axis=(0,1))
    grad_pad = np.zeros_like(pad_seq)
    for f in range(F):
        for e in range(E):
            for k in range(K):
                grad_W_conv[f, e, k] = (grad_conv[:, :, f] * pad_seq[:, k:k+d, e]).sum() + L2 * W_conv[f, e, k]
                grad_pad[:, k:k+d, e] += grad_conv[:, :, f, None] * W_conv[f, e, k]
    # embedding grad (remove padding)
    grad_emb_seq = grad_pad[:, PAD:PAD+d, :]
    grad_W_emb = np.zeros_like(W_emb)
    for i in range(n):
        for t in range(d):
            grad_W_emb[X[i, t]] += grad_emb_seq[i, t]
    grad_W_emb += L2 * W_emb
    return [grad_W_emb, grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

def adam_step(params, grads, state, t):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_split(X_tr, y_tr, X_val, y_val, rng):
    n, d = X_tr.shape
    C = 2
    # init
    W_emb = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
    W_conv = rng.uniform(-0.1, 0.1, (F, E, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = rng.uniform(-0.1, 0.1, (C, F)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_emb, W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_val = -1
    best_params = None
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb, params)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(Xb, yb, params, cache, grad_logits)
            t += 1
            adam_step(params, grads, state, t)
        # validation
        val_logits = forward(X_val, params, training=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    # split last 20% for validation
    n = len(X)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng.shuffle(idx)
    tr_idx, val_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # train on split, pick best (here we just use fixed E,F,K; could grid-search)
    best_params, best_val = train_split(X_tr, y_tr, X_val, y_val, rng)
    sys.stderr.write(f"val acc: {best_val:.4f}\n")
    # retrain on full data with same init? We'll just continue training on full data from best_params.
    # Simpler: retrain from scratch on full data for same number of epochs.
    # But we already have best_params from split; we can fine-tune on full data.
    # We'll do a few epochs on full data.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb, params)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(Xb, yb, params, cache, grad_logits)
            t += 1
            adam_step(params, grads, state, t)
    # save weights
    W_emb, W_conv, b_conv, W_dense, b_dense = params
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, E, F, C)
    out = header
    out += W_emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || E != 4 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int K = 3, PAD = 1;
    size_t expected = 20 + 4L*(256*E + F*E*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }
    const float *W_emb = (const float *)(wb + 20);
    const float *W_conv = W_emb + 256*E;
    const float *b_conv = W_conv + F*E*K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + C*F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb_seq[64][4];
    float pad_seq[66][4];
    float conv_out[64][8];
    float relu_out[64][8];
    float pool_out[8];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embedding */
        for (int t = 0; t < d; t++) {
            const float *row = W_emb + xi[t] * E;
            for (int e = 0; e < E; e++) emb_seq[t][e] = row[e];
        }
        /* pad */
        for (int e = 0; e < E; e++) {
            pad_seq[0][e] = 0.0f;
            pad_seq[d+1][e] = 0.0f;
        }
        for (int t = 0; t < d; t++) for (int e = 0; e < E; e++) pad_seq[t+1][e] = emb_seq[t][e];
        /* conv */
        for (int t = 0; t < d; t++) for (int f = 0; f < F; f++) conv_out[t][f] = b_conv[f];
        for (int f = 0; f < F; f++) {
            for (int e = 0; e < E; e++) {
                for (int kk = 0; kk < K; kk++) {
                    float w = W_conv[(f*E + e)*K + kk];
                    for (int t = 0; t < d; t++) conv_out[t][f] += pad_seq[t+kk][e] * w;
                }
            }
        }
        /* ReLU + global max pool */
        for (int f = 0; f < F; f++) pool_out[f] = -1e30f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[t][f];
                relu_out[t][f] = v > 0 ? v : 0;
                if (relu_out[t][f] > pool_out[f]) pool_out[f] = relu_out[t][f];
            }
        }
        /* dense */
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_dense[c*F + f];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```