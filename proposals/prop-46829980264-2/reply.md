```hypothesis
Factorization Machine (FM) with per-feature-value embeddings captures pairwise interactions (e.g., education×occupation) crucial for Adult, where linear models miss combinatorial effects. It adds only O(d·k) parameters (d=14 features, k=embedding dim) vs MLP's O(d·h), so should beat label-linear (0.8524) at similar inference cost. Failure: dev accuracy ≤0.8524 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks: 2nd-order interactions via factorized embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of 14 byte features (0-255) gets a k-dim embedding and a linear weight.
Loss: binary cross-entropy. Adam lr=1e-2, L2=1e-5, batch=256, epochs=min(50, ceil(300000/n)).
Tunes k in {4,8,16} on last 20% of train (tuning split), then retrains on all.
Exports: magic 0x464D3132, d, k, C=2; float32 bias, lin[d][256], emb[d][256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 300000, 50
K_CHOICES = (4, 8, 16)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(lin_w, emb, X_idx, bias):
    """X_idx: (n, d) uint8. Returns logits (n,)."""
    n, d = X_idx.shape
    k = emb.shape[2]
    # Linear part
    logits = np.full(n, bias, np.float32)
    for j in range(d):
        logits += lin_w[j, X_idx[:, j]]
    # Interaction part: 0.5 * ((sum e)^2 - sum e^2) summed over k
    sum_emb = np.zeros((n, k), np.float32)
    sum_emb_sq = np.zeros((n, k), np.float32)
    for j in range(d):
        e = emb[j, X_idx[:, j]]  # (n, k)
        sum_emb += e
        sum_emb_sq += e * e
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    logits += inter
    return logits


def fm_backward(lin_w, emb, X_idx, y, logits, lr, l2, batch_size):
    """SGD update for one batch. Returns updated lin_w, emb, bias_grad."""
    n, d = X_idx.shape
    k = emb.shape[2]
    # Sigmoid gradient
    probs = 1.0 / (1.0 + np.exp(-logits))
    grad = (probs - y).astype(np.float32)  # (n,)
    # Linear gradients
    lin_grad = np.zeros_like(lin_w)
    for j in range(d):
        np.add.at(lin_grad[j], X_idx[:, j], grad)
    lin_grad /= batch_size
    lin_grad += l2 * lin_w
    # Embedding gradients
    emb_grad = np.zeros_like(emb)
    # Compute sum of embeddings per sample
    sum_emb = np.zeros((n, k), np.float32)
    for j in range(d):
        sum_emb += emb[j, X_idx[:, j]]
    # For each feature, grad = grad_i * (sum_emb - e_i)
    for j in range(d):
        e = emb[j, X_idx[:, j]]  # (n, k)
        g = grad[:, None] * (sum_emb - e)  # (n, k)
        np.add.at(emb_grad[j], X_idx[:, j], g)
    emb_grad /= batch_size
    emb_grad += l2 * emb
    bias_grad = grad.mean()
    return lin_grad, emb_grad, bias_grad


def evaluate(lin_w, emb, bias, X_idx, y):
    logits = fm_forward(lin_w, emb, X_idx, bias)
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()


def train_fm(X_idx, y, k, rng, n_epochs, batch_size, lr, l2, verbose=False):
    n, d = X_idx.shape
    lin_w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_lin, v_lin = np.zeros_like(lin_w), np.zeros_like(lin_w)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_bias, v_bias = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xi, yi = X_idx[idx], y[idx]
            bs = len(yi)
            logits = fm_forward(lin_w, emb, xi, bias)
            lin_grad, emb_grad, bias_grad = fm_backward(lin_w, emb, xi, yi, logits, lr, l2, bs)
            t += 1
            # Adam update
            m_lin = beta1 * m_lin + (1 - beta1) * lin_grad
            v_lin = beta2 * v_lin + (1 - beta2) * lin_grad * lin_grad
            m_emb = beta1 * m_emb + (1 - beta1) * emb_grad
            v_emb = beta2 * v_emb + (1 - beta2) * emb_grad * emb_grad
            m_bias = beta1 * m_bias + (1 - beta1) * bias_grad
            v_bias = beta2 * v_bias + (1 - beta2) * bias_grad * bias_grad
            lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
            lin_w -= lr_t * m_lin / (np.sqrt(v_lin) + eps)
            emb -= lr_t * m_emb / (np.sqrt(v_emb) + eps)
            bias -= lr_t * m_bias / (math.sqrt(v_bias) + eps)
    return lin_w, emb, bias


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2 and d == 14
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)
    # Split tuning (last 20%)
    tune_start = int(n * 0.8)
    X_train, y_train = X_bytes[:tune_start], y[:tune_start]
    X_tune, y_tune = X_bytes[tune_start:], y[tune_start:]
    n_train = X_train.shape[0]
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    # Tune k
    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        lin_w, emb, bias = train_fm(X_train, y_train, k, np.random.default_rng(SEED), n_epochs, BATCH, LR, L2)
        acc = evaluate(lin_w, emb, bias, X_tune, y_tune)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # Retrain on all data with best_k
    lin_w, emb, bias = train_fm(X_bytes, y, best_k, np.random.default_rng(SEED), n_epochs, BATCH, LR, L2)
    # Pack weights
    out = struct.pack("<4i", 0x464D3132, d, best_k, C)
    out += struct.pack("<f", bias)
    out += lin_w.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = *p++;                     // bias
    const float *lin = p; p += d * 256;    // lin[d][256]
    const float *emb = p;                  // emb[d][256][k]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = bias;
        // Zero sum_emb
        for (int u = 0; u < k; u++) sum_emb[u] = 0.0f;
        // Linear + accumulate embeddings
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += lin[j * 256 + v];
            const float *e = emb + (j * 256 + v) * k;
            for (int u = 0; u < k; u++) sum_emb[u] += e[u];
        }
        // Interaction: 0.5 * (sum^2 - sum_sq)
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float s = sum_emb[u];
            inter += s * s;
        }
        // Subtract sum of squares (need to recompute or track)
        // Recompute sum of squares
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = emb + (j * 256 + v) * k;
            for (int u = 0; u < k; u++) sum_sq += e[u] * e[u];
        }
        inter = 0.5f * (inter - sum_sq);
        logit += inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_emb);
    return 0;
}
```