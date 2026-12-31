```hypothesis
Factorization machines (FM) learn pairwise interactions via low-rank embeddings, which are crucial for tabular data with many categorical features like Adult. The model adds only O(d * 256 * k) parameters (k=8) and computes interactions in O(d*k) time, so it should beat label-linear (0.8524) while staying fast. If dev accuracy ≤ 0.8524, the hypothesis fails.
```
```python
"""Factorization machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]  # embedding sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, w0, w, v, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(w[np.arange(d), X.T], axis=0)  # (n,)
    # interaction part
    # gather embeddings: (n, d, k)
    emb = v[np.arange(d), X.T].transpose(1, 0, 2)
    sum_v = emb.sum(axis=1)                 # (n, k)
    sum_v2 = (emb ** 2).sum(axis=1)         # (n, k)
    inter = 0.5 * ((sum_v ** 2).sum(axis=1) - sum_v2.sum(axis=1))
    return lin + inter


def fm_backward(X, y, w0, w, v, k, lr, l2, state, t):
    """One Adam step on a batch. Returns updated params and state."""
    n, d = X.shape
    # forward
    emb = v[np.arange(d), X.T].transpose(1, 0, 2)   # (n, d, k)
    sum_v = emb.sum(axis=1)                         # (n, k)
    lin = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    inter = 0.5 * ((sum_v ** 2).sum(axis=1) - (emb ** 2).sum(axis=(1, 2)))
    logits = lin + inter
    probs = sigmoid(logits)
    grad_logit = (probs - y).astype(np.float32)     # (n,)

    # gradients
    g_w0 = grad_logit.mean()
    g_w = np.zeros_like(w)
    g_v = np.zeros_like(v)

    # linear weights gradient
    for j in range(d):
        idx = X[:, j]
        np.add.at(g_w[j], idx, grad_logit)
    g_w /= n

    # embedding gradients
    # dL/dv_i = grad_logit * (sum_v - v_i)
    for j in range(d):
        idx = X[:, j]
        v_i = v[j, idx]                     # (n, k)
        factor = grad_logit[:, None] * (sum_v - v_i)   # (n, k)
        np.add.at(g_v[j], idx, factor)
    g_v /= n

    # L2 regularization
    g_w += l2 * w
    g_v += l2 * v

    # Adam update
    params = [w0, w, v]
    grads = [g_w0, g_w, g_v]
    new_params = []
    new_state = []
    for p, gr, (m, v_adam) in zip(params, grads, state):
        m = 0.9 * m + 0.1 * gr
        v_adam = 0.999 * v_adam + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v_adam / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v_adam))
    return new_params, new_state


def train_fm(X, y, k, epochs, rng, valid_data=None):
    n, d = X.shape
    C = 2
    # init
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    state = [
        (np.float32(0.0), np.float32(0.0)),
        (np.zeros_like(w), np.zeros_like(w)),
        (np.zeros_like(v), np.zeros_like(v)),
    ]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            t += 1
            (w0, w, v), state = fm_backward(Xb, yb, w0, w, v, k, LR, L2, state, t)
    return w0, w, v


def evaluate(X, y, w0, w, v, k):
    logits = fm_forward(X, w0, w, v, k)
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))
    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        rng_k = np.random.default_rng(SEED + k)
        w0, w, v = train_fm(X_tr, y_tr, k, epochs, rng_k)
        acc = evaluate(X_val, y_val, w0, w, v, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # final training on all data
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_final = np.random.default_rng(SEED + best_k)
    w0, w, v = train_fm(X, y, best_k, epochs_full, rng_final)

    # write weights
    magic = 0x464D4C31  # "LMF1"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array(w0, dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class index (0 or 1). */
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
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float linear = w0;
        for (int j = 0; j < k; j++) sum_v[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[(long)j * 256 + val];
            const float *v_ptr = v + ((long)j * 256 + val) * k;
            for (int u = 0; u < k; u++) sum_v[u] += v_ptr[u];
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float s = sum_v[u];
            inter += s * s;
        }
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const float *v_ptr = v + ((long)j * 256 + val) * k;
            for (int u = 0; u < k; u++) inter -= v_ptr[u] * v_ptr[u];
        }
        inter *= 0.5f;
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    return 0;
}
```