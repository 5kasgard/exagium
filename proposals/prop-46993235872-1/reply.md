```hypothesis
Family: label-cnn (1D convolution over per-position byte embeddings).
Why: Character-level language modeling benefits from local n-gram features; a tiny CNN captures position-invariant patterns (e.g., "ing", "the") more efficiently than a full n-gram table and generalizes better than linear models. The 16-byte context is wide enough for 3-5 gram convolutions.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-linear by >2×, the approach does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train.in)
E = 16          # embedding size per position
K = 3           # convolution kernel size
F = 32          # number of filters
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)

def init_params(d, C, rng):
    # embedding: (d, 256, E)
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    # conv: (F, K, E)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc: (F, C)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, fc_w, fc_b]

def forward(params, X):
    emb, conv_w, conv_b, fc_w, fc_b = params
    B, d = X.shape
    # embedding lookup
    emb_seq = np.stack([emb[j, X[:, j]] for j in range(d)], axis=1)  # (B, d, E)
    # valid convolution
    L_out = d - K + 1
    conv_out = np.zeros((B, L_out, F), np.float32)
    for f in range(F):
        for k in range(K):
            conv_out[:, :, f] += emb_seq[:, k:k+L_out] @ conv_w[f, k].T
        conv_out[:, :, f] += conv_b[f]
    # ReLU
    relu_out = np.maximum(conv_out, 0)
    # max pooling over positions
    pool_out = relu_out.max(axis=1)  # (B, F)
    pool_argmax = relu_out.argmax(axis=1)  # (B, F)
    # fully connected
    logits = pool_out @ fc_w + fc_b
    return logits, (emb_seq, conv_out, relu_out, pool_out, pool_argmax)

def backward(params, cache, dlogits, X):
    emb, conv_w, conv_b, fc_w, fc_b = params
    emb_seq, conv_out, relu_out, pool_out, pool_argmax = cache
    B, d = X.shape
    L_out = d - K + 1
    # fc gradient
    dfc_w = pool_out.T @ dlogits
    dfc_b = dlogits.sum(axis=0)
    dpool = dlogits @ fc_w.T  # (B, F)
    # max pooling gradient
    drelu = np.zeros_like(relu_out)
    for b in range(B):
        for f in range(F):
            drelu[b, pool_argmax[b, f], f] = dpool[b, f]
    # ReLU gradient
    dconv = drelu * (conv_out > 0)
    # convolution gradient
    dconv_w = np.zeros_like(conv_w)
    dconv_b = dconv.sum(axis=(0, 1))
    demb_seq = np.zeros_like(emb_seq)
    for f in range(F):
        for k in range(K):
            dconv_w[f, k] = dconv[:, :, f].T @ emb_seq[:, k:k+L_out]
            demb_seq[:, k:k+L_out] += dconv[:, :, f, None] * conv_w[f, k]
    # embedding gradient (accumulate per position and byte value)
    demb = np.zeros_like(emb)
    for j in range(d):
        # X[:, j] gives byte values for position j
        # demb_seq[:, j] has shape (B, E)
        np.add.at(demb[j], X[:, j], demb_seq[:, j])
    return [demb, dconv_w, dconv_b, dfc_w, dfc_b]

def adam_step(params, grads, state, t, lr, l2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(params, X, y):
    logits, _ = forward(params, X)
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_all.shape[1], card["classes"]
    n = len(X_all)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]

    params = init_params(d, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_val_acc, best_epoch, best_params = -1, 0, None
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            batch_idx = order[s:s+BATCH]
            Xb, yb = X_train[batch_idx], y_train[batch_idx]
            logits, cache = forward(params, Xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(params, cache, dlogits, Xb)
            t += 1
            adam_step(params, grads, state, t, LR, L2)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    params = init_params(d, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            Xb, yb = X_all[batch_idx], y_all[batch_idx]
            logits, cache = forward(params, Xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(params, cache, dlogits, Xb)
            t += 1
            adam_step(params, grads, state, t, LR, L2)

    # save weights
    emb, conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E4C  # "CNNL"
    header = struct.pack("<5i", magic, d, E, K, F)
    out = header + emb.astype("<f4").tobytes() + conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() + fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 20 || hd[0] != 0x434E4E4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4];
    int C = 65;
    if (d != 16 || E <= 0 || K <= 0 || F <= 0 || C <= 0) { fprintf(stderr, "bad hyperparams\n"); return 3; }
    size_t n_emb = (size_t)d * 256 * E;
    size_t n_conv_w = (size_t)F * K * E;
    size_t n_conv_b = F;
    size_t n_fc_w = (size_t)F * C;
    size_t n_fc_b = C;
    size_t total_floats = 5 + n_emb + n_conv_w + n_conv_b + n_fc_w + n_fc_b;
    if (nw != (long)(total_floats * 4)) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += n_emb;
    const float *conv_w = p; p += n_conv_w;
    const float *conv_b = p; p += n_conv_b;
    const float *fc_w = p; p += n_fc_w;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L_out = d - K + 1;
    float *emb_seq = malloc((size_t)d * E * sizeof(float));
    float *conv_out = malloc((size_t)L_out * F * sizeof(float));
    float *pool_out = malloc((size_t)F * sizeof(float));
    int *pool_argmax = malloc((size_t)F * sizeof(int));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(emb_seq + (size_t)j * E, e, E * sizeof(float));
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (size_t)f * K * E;
            float *out_f = conv_out + f;
            for (int l = 0; l < L_out; l++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb_seq + (size_t)(l + kk) * E;
                    const float *w = wf + (size_t)kk * E;
                    for (int e_idx = 0; e_idx < E; e_idx++) sum += e[e_idx] * w[e_idx];
                }
                out_f[(size_t)l * F] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // max pooling
        for (int f = 0; f < F; f++) {
            float best = -1e30f; int best_l = 0;
            for (int l = 0; l < L_out; l++) {
                float v = conv_out[(size_t)l * F + f];
                if (v > best) { best = v; best_l = l; }
            }
            pool_out[f] = best;
            pool_argmax[f] = best_l;
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[(size_t)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pool_out); free(pool_argmax); free(logits);
    return 0;
}
```