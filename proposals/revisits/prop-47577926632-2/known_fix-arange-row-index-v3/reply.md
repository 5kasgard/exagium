```hypothesis
Family: label-fm (Factorization Machine for tabular classification).
Why: Adult has mixed categorical/ordinal features; FM captures pairwise interactions with low-rank embeddings, improving over linear models while staying fast and small. The 14 features with 256 values each yield a compact model (d*256*(1+k) params). With k=8, it should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower inference cost (O(d*k) per item).
Failure: If dev accuracy <= 0.8524 or inference cost exceeds label-linear by >2x, the model does not justify its complexity.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 123), single thread, stdlib + numpy.
Exports: magic 0x464D4C31, d, k, C; float32 linear[d*256], emb[d*256*k], bias."""
import json, math, struct, sys

import numpy as np

SEED = 123
# Hyperparameter grid for tuning on last 20% of train.in
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
EPOCHS = 20
BATCH = 64
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, k, lr, epochs, batch, l2, seed, X_val=None, y_val=None):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # linear weights: d * 256
    linear = np.zeros((d, 256), dtype=np.float32)
    # embeddings: d * 256 * k
    emb = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_linear, v_linear = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = len(idx)
            # forward
            lin_sum = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (b,)
            emb_sum = np.sum(emb[np.arange(d), xb.T], axis=0)            # (b, k)
            emb_sq_sum = np.sum(emb[np.arange(d), xb.T] ** 2, axis=0)    # (b, k)
            interaction = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
            score = lin_sum + interaction
            prob = sigmoid(score)
            # loss gradient
            g = (prob - yb) / bsize  # (b,)
            # gradients
            # linear
            grad_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_linear[j], xb[:, j], g)
            grad_linear += l2 * linear
            # embeddings
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                e_j = emb[j, xb[:, j]]          # (b, k)
                # g * (emb_sum - e_j) for each sample
                g_exp = g[:, None] * (emb_sum - e_j)  # (b, k)
                np.add.at(grad_emb[j], xb[:, j], g_exp)
            grad_emb += l2 * emb
            # bias
            grad_bias = np.float32(g.sum())
            # Adam update
            t += 1
            for param, grad, m, v in [
                (linear, grad_linear, m_linear, v_linear),
                (emb, grad_emb, m_emb, v_emb),
                (bias, grad_bias, m_bias, v_bias)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        if X_val is not None:
            val_score = bias + np.sum(linear[np.arange(d), X_val.T], axis=0)
            val_emb_sum = np.sum(emb[np.arange(d), X_val.T], axis=0)
            val_emb_sq_sum = np.sum(emb[np.arange(d), X_val.T] ** 2, axis=0)
            val_interaction = 0.5 * np.sum(val_emb_sum ** 2 - val_emb_sq_sum, axis=1)
            val_score += val_interaction
            val_pred = (val_score > 0).astype(np.int64)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (linear.copy(), emb.copy(), bias)
    if best_params is not None:
        linear, emb, bias = best_params
    return linear, emb, bias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # grid search
    best_acc = -1.0
    best_k, best_lr = K_CHOICES[0], LR_CHOICES[0]
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            linear, emb, bias = train_fm(X_train, y_train, k, lr, EPOCHS, BATCH, L2, SEED, X_val, y_val)
            # evaluate on validation
            val_score = bias + np.sum(linear[np.arange(d), X_val.T], axis=0)
            val_emb_sum = np.sum(emb[np.arange(d), X_val.T], axis=0)
            val_emb_sq_sum = np.sum(emb[np.arange(d), X_val.T] ** 2, axis=0)
            val_interaction = 0.5 * np.sum(val_emb_sum ** 2 - val_emb_sq_sum, axis=1)
            val_score += val_interaction
            val_pred = (val_score > 0).astype(np.int64)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_acc:
                best_acc = val_acc
                best_k, best_lr = k, lr
    # retrain on full data with best hyperparameters
    linear, emb, bias = train_fm(X, y, best_k, best_lr, EPOCHS, BATCH, L2, SEED)
    # write weights.bin
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d * 256 * (1L + k) + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + d * 256;
    const float bias = emb[d * 256 * k];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float score = bias;
        // reset emb_sum
        for (int l = 0; l < k; l++) emb_sum[l] = 0.0f;
        // linear part and accumulate embeddings
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            score += linear[j * 256 + v];
            const float *e = emb + (j * 256 + v) * k;
            for (int l = 0; l < k; l++) emb_sum[l] += e[l];
        }
        // interaction
        float inter = 0.0f;
        for (int l = 0; l < k; l++) inter += emb_sum[l] * emb_sum[l];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *e = emb + (j * 256 + v) * k;
            for (int l = 0; l < k; l++) inter -= e[l] * e[l];
        }
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(emb_sum);
    return 0;
}
```