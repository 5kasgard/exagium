```hypothesis
Family: label-conv1d. A tiny 1D CNN (4 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes. It should capture local temporal anomalies (spike, level shift, frequency change) that a linear model misses, while adding only ~34 learnable params + 128 norm params. If dev accuracy doesn't beat label-linear by ≥1 pp, the convolutional inductive bias isn't helping.
```

```python
"""label-conv1d: tiny 1D CNN for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1,4,k=5) -> ReLU -> GlobalMaxPool -> Linear(4,2).
Weights format (little-endian):
  magic=0x434F4E56 ("CONV"), d=64, C=2, F=4, K=5
  float32 mean[64], std[64]
  float32 conv_w[4][5], conv_b[4]
  float32 lin_w[4][2], lin_b[2]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
BATCH = 64
MAX_EPOCHS = 200
VAL_FRACTION = 0.2  # last 20% for tuning
F, K = 4, 5  # filters, kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    n = X_bytes.shape[0]
    val_split = int(n * (1 - VAL_FRACTION))
    idx = np.arange(n)
    rng.shuffle(idx)  # shuffle once for validation split, but keep order for final train
    train_idx, val_idx = idx[:val_split], idx[val_split:]

    # per-position normalization on training set only
    X_train = X_bytes[train_idx].astype(np.float32)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    y_train = y[train_idx]
    X_val_n = normalize(X_bytes[val_idx].astype(np.float32))
    y_val = y[val_idx]

    # He init for conv, Xavier for linear
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_n):
        # X_n: (N, 64)
        N = X_n.shape[0]
        # conv: (N, 60, F)
        out_len = d - K + 1
        conv_out = np.zeros((N, out_len, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += X_n[:, k:k+out_len] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool -> (N, F)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out

    def loss_grad(logits, y_true):
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return probs / len(y_true)  # (N, C)

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch = X_train_n[idx_batch]
            y_batch = y_train[idx_batch]

            logits, pooled, conv_out = forward(X_batch)
            g = loss_grad(logits, y_batch)  # (B, C)

            # gradients
            grad_lin_w = pooled.T @ g
            grad_lin_b = g.sum(axis=0)

            # backprop through pool (max)
            # conv_out: (B, out_len, F)
            # gradient wrt pooled: (B, F) = g @ lin_w.T
            grad_pooled = g @ lin_w.T  # (B, F)
            # scatter to max positions
            grad_conv_out = np.zeros_like(conv_out)
            # argmax along axis=1
            max_pos = conv_out.argmax(axis=1)  # (B, F)
            for b in range(len(idx_batch)):
                for f in range(F):
                    grad_conv_out[b, max_pos[b, f], f] = grad_pooled[b, f]

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (X_batch[:, k:k+out_len] * grad_conv_out[:, :, f]).sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits, _, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch > 20:  # early stop
            break

    # retrain on all data for best_epoch epochs
    X_all_n = normalize(X_bytes.astype(np.float32))
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch = X_all_n[idx_batch]
            y_batch = y[idx_batch]

            logits, pooled, conv_out = forward(X_batch)
            g = loss_grad(logits, y_batch)

            grad_lin_w = pooled.T @ g
            grad_lin_b = g.sum(axis=0)

            grad_pooled = g @ lin_w.T
            grad_conv_out = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)
            for b in range(len(idx_batch)):
                for f in range(F):
                    grad_conv_out[b, max_pos[b, f], f] = grad_pooled[b, f]

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (X_batch[:, k:k+out_len] * grad_conv_out[:, :, f]).sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # final weights
    conv_w, conv_b, lin_w, lin_b = params

    # write weights.bin
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class per record.
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d, C, F, K
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 lin_w[F][C], lin_b[C]
 */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 4 || K != 5) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * (2L * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_n = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc((d - K + 1) * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_n[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < out_len; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_n[p + kk] * w[kk];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];  // first position
            for (int p = 1; p < out_len; p++) {
                float v = conv_out[p * F + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```