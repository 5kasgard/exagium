```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture well. A tiny CNN (8 filters, kernel 5) adds only ~2k FLOPs/item over logistic regression but models temporal structure.  
Failure signal: If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(8 filters, kernel=5, padding=same, ReLU) -> GlobalMaxPool -> Dense(2).
Training: Adam, early stopping on last 20% of train (tuning split), then retrain on full train.
Exported weights: magic 0x434E4E31, d, C, F, K; mean[d], std[d]; conv_w[F][K], conv_b[F]; dense_w[F][C], dense_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
FILTERS = 8
KERNEL = 5

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b):  # x: (n, d), w: (F, K), b: (F) -> (n, d, F)
    n, d = x.shape
    F, K = w.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d] * w[f, k]
        out[:, :, f] += b[f]
    return np.maximum(out, 0)  # ReLU


def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # (n, C)


def evaluate(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_bytes.shape[1]
    C = card["classes"]
    F, K = FILTERS, KERNEL

    # per-position z-scoring on full train (for final normalization stats)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std

    # split: first 80% train, last 20% validation (tuning split)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # initialize parameters
    w_conv = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    b_conv = np.zeros(F, np.float32)
    w_dense = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    b_dense = np.zeros(C, np.float32)
    params = [w_conv, b_conv, w_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            h = conv1d_forward(xb, w_conv, b_conv)  # (b, d, F)
            pooled = h.max(axis=1)  # (b, F)
            logits = pooled @ w_dense + b_dense  # (b, C)
            # backward
            g = softmax_cross_entropy_grad(logits, yb)  # (b, C)
            # dense grads
            gw_dense = pooled.T @ g
            gb_dense = g.sum(axis=0)
            # pool grads: max pooling backward
            g_pool = g @ w_dense.T  # (b, F)
            # conv grads: only where h>0 and where max was achieved
            # We need to route g_pool to the positions of max in h.
            # For simplicity, we use the fact that max pooling gradient is 1 at argmax, 0 elsewhere.
            # We'll compute argmax per batch and filter.
            argmax_pos = h.argmax(axis=1)  # (b, F)
            g_conv = np.zeros_like(h)
            for b in range(len(xb)):
                for f in range(F):
                    g_conv[b, argmax_pos[b, f], f] = g_pool[b, f]
            # ReLU grad
            g_conv[h <= 0] = 0
            # conv weight grads
            xb_pad = np.pad(xb, ((0, 0), (K // 2, K // 2)), mode='constant')
            gw_conv = np.zeros_like(w_conv)
            gb_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    gw_conv[f, k] = (xb_pad[:, k:k + d] * g_conv[:, :, f]).sum()
                gb_conv[f] = g_conv[:, :, f].sum()
            grads = [gw_conv, gb_conv, gw_dense, gb_dense]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        h_val = conv1d_forward(X_val, w_conv, b_conv)
        pooled_val = h_val.max(axis=1)
        logits_val = pooled_val @ w_dense + b_dense
        val_acc = evaluate(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    w_conv, b_conv, w_dense, b_dense = best_params
    params = [w_conv, b_conv, w_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            h = conv1d_forward(xb, w_conv, b_conv)
            pooled = h.max(axis=1)
            logits = pooled @ w_dense + b_dense
            g = softmax_cross_entropy_grad(logits, yb)
            gw_dense = pooled.T @ g
            gb_dense = g.sum(axis=0)
            g_pool = g @ w_dense.T
            argmax_pos = h.argmax(axis=1)
            g_conv = np.zeros_like(h)
            for b in range(len(xb)):
                for f in range(F):
                    g_conv[b, argmax_pos[b, f], f] = g_pool[b, f]
            g_conv[h <= 0] = 0
            xb_pad = np.pad(xb, ((0, 0), (K // 2, K // 2)), mode='constant')
            gw_conv = np.zeros_like(w_conv)
            gb_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    gw_conv[f, k] = (xb_pad[:, k:k + d] * g_conv[:, :, f]).sum()
                gb_conv[f] = g_conv[:, :, f].sum()
            grads = [gw_conv, gb_conv, gw_dense, gb_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    w_conv, b_conv, w_dense, b_dense = params

    # write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = bytearray()
    body += mean.astype("<f4").tobytes()
    body += std.astype("<f4").tobytes()
    body += w_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += w_dense.astype("<f4").tobytes()
    body += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1). */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || F <= 0 || K != 5) { fprintf(stderr, "unsupported model config\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=same, ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? in_f[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_f); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```