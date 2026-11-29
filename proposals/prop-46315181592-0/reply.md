```hypothesis
We propose a factorization machine with a linear output layer (label-fm). It captures pairwise feature interactions via low-rank embeddings, which is crucial for tabular data like Adult where feature combinations (e.g., education and occupation) are predictive. The model remains fast at inference (O(d*k)) and small (d*256*k parameters). If it does not beat label-linear on dev accuracy, or its inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""Factorization Machine with linear output layer for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 linear[d*256], emb[d*256*k], W_out[(k+2)*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
LR = 3e-3
L2 = 1e-4
K_CANDIDATES = [4, 8, 16]
LR_CANDIDATES = [1e-3, 3e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def forward(X, linear, emb, W_out, b_out, d, k, C):
    n = X.shape[0]
    # linear part: (n,)
    lin = linear[np.arange(d), X].sum(axis=1)
    # embeddings: (n, d, k)
    e = emb[np.arange(d), X]  # (n, d, k)
    sum_v = e.sum(axis=1)                 # (n, k)
    sum_v_sq = (e * e).sum(axis=1)        # (n, k)
    interaction = 0.5 * ((sum_v * sum_v - sum_v_sq).sum(axis=1))  # (n,)
    # features: (n, k+2)
    feats = np.concatenate([sum_v, interaction[:, None], lin[:, None]], axis=1)
    logits = feats @ W_out + b_out        # (n, C)
    return logits


def loss_grad(logits, y, C):
    n = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp_log = np.exp(logits - max_log)
    probs = exp_log / exp_log.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    return probs.astype(np.float32)


def train_one(X, y, d, k, C, lr, epochs, rng):
    # parameters
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.uniform(-1, 1, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (k + 2, C)) * math.sqrt(6.0 / (k + 2))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [linear, emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            # forward
            lin = linear[np.arange(d), Xb].sum(axis=1)
            e = emb[np.arange(d), Xb]
            sum_v = e.sum(axis=1)
            sum_v_sq = (e * e).sum(axis=1)
            interaction = 0.5 * ((sum_v * sum_v - sum_v_sq).sum(axis=1))
            feats = np.concatenate([sum_v, interaction[:, None], lin[:, None]], axis=1)
            logits = feats @ W_out + b_out
            # loss gradient
            g = loss_grad(logits, yb, C)  # (batch, C)
            # gradients
            # dL/dW_out = feats.T @ g
            grad_W_out = feats.T @ g + L2 * W_out
            grad_b_out = g.sum(axis=0)
            # dL/dfeats = g @ W_out.T
            grad_feats = g @ W_out.T  # (batch, k+2)
            grad_sum_v = grad_feats[:, :k]
            grad_interaction = grad_feats[:, k]
            grad_lin = grad_feats[:, k+1]
            # dL/demb
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                vals = Xb[:, j]
                # grad_sum_v contributes directly
                grad_emb[j, vals] += grad_sum_v
                # grad_interaction: 0.5 * (2*sum_v - 2*emb) = sum_v - emb
                # sum_v is (batch, k), emb[j,vals] is (batch, k)
                grad_emb[j, vals] += grad_interaction[:, None] * (sum_v - emb[j, vals])
                # grad_lin
                grad_linear = np.zeros((d, 256), np.float32)
                grad_linear[j, vals] += grad_lin[:, None]
            grad_linear += L2 * linear
            grad_emb += L2 * emb
            grads = [grad_linear, grad_emb, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params, d, k, C):
    linear, emb, W_out, b_out = params
    logits = forward(X, linear, emb, W_out, b_out, d, k, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20% in file order
    n_val = n // 5
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_k = None
    best_lr = None
    best_epochs = None
    # grid search
    for k in K_CANDIDATES:
        for lr in LR_CANDIDATES:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
            params = train_one(X_train, y_train, d, k, C, lr, epochs, rng)
            acc = evaluate(X_val, y_val, params, d, k, C)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_k = k
                best_lr = lr
                best_epochs = epochs
    # retrain on full data with best hyperparameters
    rng = np.random.default_rng(SEED)
    final_params = train_one(X, y, d, best_k, C, best_lr, best_epochs, rng)
    linear, emb, W_out, b_out = final_params
    # pack weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D4C31, d, best_k, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine with linear output layer for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 +
        4L * d * 256 +                 /* linear */
        4L * d * 256 * k +             /* emb */
        4L * (k + 2) * C +             /* W_out */
        4L * C;                        /* b_out */
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;
    const float *W_out = emb + (long)d * 256 * k;
    const float *b_out = W_out + (long)(k + 2) * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }
        float lin_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float e = emb[base + u];
                sum_v[u] += e;
                sum_v_sq[u] += e * e;
            }
            lin_sum += linear[(long)j * 256 + v];
        }
        float interaction = 0.0f;
        for (int u = 0; u < k; u++) interaction += sum_v[u] * sum_v[u] - sum_v_sq[u];
        interaction *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int u = 0; u < k; u++) {
            float f = sum_v[u];
            for (int c = 0; c < C; c++) scores[c] += f * W_out[(long)u * C + c];
        }
        for (int c = 0; c < C; c++) scores[c] += interaction * W_out[(long)k * C + c];
        for (int c = 0; c < C; c++) scores[c] += lin_sum * W_out[(long)(k + 1) * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```