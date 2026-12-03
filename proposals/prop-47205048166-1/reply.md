```hypothesis
Family: label-fm (Factorization Machine with shared interaction embeddings).
Why: Captures all pairwise interactions between the 16 context positions via low-rank factorization (rank k), crucial for character-level language modeling, while remaining computationally efficient (O(d*k) per item).
Failure: If dev accuracy is not substantially above label-linear (0.3375) and below label-kn (0.5157), or if CPU cost exceeds label-kn.
```

```python
"""Factorization Machine for next-character prediction: shared rank-k interaction embeddings
   plus class-specific linear weights. train.py: python3 -s -P train.py card.json train.in train.key weights.bin
   (deterministic: fixed seed, single thread, numpy only)."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid (chosen on tuning split, last 20% of train.in)
K_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2_CHOICES = [0.0, 1e-4]
SEED = 1
BATCH = 256
EPOCHS_GRID = 5
EPOCHS_FULL = 30
SAMPLES_PER_EPOCH = 600000  # for epoch count ceiling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_tune(X, y):
    n = X.shape[0]
    tune_n = n // 5  # last 20%
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]

def init_params(d, C, k, rng):
    # v: (d, 65, k) shared interaction embeddings
    v = rng.normal(0, 0.01, (d, 65, k)).astype(np.float32)
    # w: (C, d, 65) class-specific linear weights
    w = rng.normal(0, 0.01, (C, d, 65)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    return v, w, bias

def forward(v, w, bias, X):
    """X: (B, d) uint8. Returns logits (B, C), inter (B,), sum_vec (B, k)"""
    B, d = X.shape
    C = w.shape[0]
    k = v.shape[2]
    # gather embeddings for each position: (B, d, k)
    Vx = v[np.arange(d), X]  # advanced indexing: (d, B, k) -> transpose
    Vx = Vx.transpose(1, 0, 2)  # (B, d, k)
    sum_vec = Vx.sum(axis=1)  # (B, k)
    # inter = 0.5 * (|sum_vec|^2 - sum_i |Vx_i|^2)
    sq_sum = (sum_vec * sum_vec).sum(axis=1)  # (B,)
    sum_sq = (Vx * Vx).sum(axis=(1, 2))  # (B,)
    inter = 0.5 * (sq_sum - sum_sq)  # (B,)
    # linear part: bias + sum_j w[:, j, X[:, j]]
    linear = bias[None, :]  # (1, C)
    for j in range(d):
        linear += w[:, j, X[:, j]].T  # (B, C)
    logits = linear + inter[:, None]
    return logits, inter, sum_vec, Vx

def loss_and_grad(v, w, bias, X, y, l2):
    B, d = X.shape
    C = w.shape[0]
    k = v.shape[2]
    logits, inter, sum_vec, Vx = forward(v, w, bias, X)
    # softmax + cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    probs /= B  # dlogits
    loss = -np.log(np.clip(probs[np.arange(B), y] * (-B) + 1, 1e-12, 1.0)).mean()  # approximate
    # gradients
    dbias = probs.sum(axis=0)  # (C,)
    dw = np.zeros_like(w)
    for j in range(d):
        # dw[:, j, cat] += sum_{b: X[b,j]==cat} probs[b, :]
        for cat in range(65):
            mask = (X[:, j] == cat)
            if mask.any():
                dw[:, j, cat] += probs[mask].sum(axis=0)
    # d_inter = sum_c dlogits = probs.sum(axis=1)  (B,)
    d_inter = probs.sum(axis=1)  # (B,)
    # dVx = d_inter[:, None, None] * (sum_vec[:, None, :] - Vx)  (B, d, k)
    dVx = d_inter[:, None, None] * (sum_vec[:, None, :] - Vx)
    dv = np.zeros_like(v)
    for j in range(d):
        for cat in range(65):
            mask = (X[:, j] == cat)
            if mask.any():
                dv[j, cat] += dVx[mask].sum(axis=0)
    # L2 regularization gradients
    if l2:
        dv += l2 * v
        dw += l2 * w
        dbias += l2 * bias
    return loss, dv, dw, dbias

def adam_step(params, grads, states, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    for p, g, (m, v) in zip(params, grads, states):
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(v, w, bias, X, y):
    logits, _, _, _ = forward(v, w, bias, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_one_config(Xtr, ytr, Xval, yval, d, C, k, lr, l2, rng):
    v, w, bias = init_params(d, C, k, rng)
    params = [v, w, bias]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xtr.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    max_epochs = min(EPOCHS_GRID, math.ceil(SAMPLES_PER_EPOCH / n))
    t = 0
    best_val = 0.0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xtr[idx], ytr[idx]
            loss, dv, dw, dbias = loss_and_grad(v, w, bias, Xb, yb, l2)
            t += 1
            adam_step(params, [dv, dw, dbias], states, lr, t)
        val_acc = evaluate(v, w, bias, Xval, yval)
        if val_acc > best_val:
            best_val = val_acc
    return best_val, v, w, bias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    Xtr, ytr, Xval, yval = split_train_tune(X, y)
    print(f"Train {Xtr.shape[0]}, Tune {Xval.shape[0]}", file=sys.stderr)
    # grid search
    best_score = -1
    best_cfg = None
    best_params = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                rng_grid = np.random.default_rng(SEED + k*100 + int(lr*10000) + int(l2*100000))
                score, v, w, bias = train_one_config(Xtr, ytr, Xval, yval, d, C, k, lr, l2, rng_grid)
                print(f"k={k} lr={lr} l2={l2} -> val_acc={score:.4f}", file=sys.stderr)
                if score > best_score:
                    best_score = score
                    best_cfg = (k, lr, l2)
                    best_params = (v.copy(), w.copy(), bias.copy())
    print(f"Best: k={best_cfg[0]} lr={best_cfg[1]} l2={best_cfg[2]} val_acc={best_score:.4f}", file=sys.stderr)
    # retrain on full data
    k, lr, l2 = best_cfg
    v, w, bias = best_params
    params = [v, w, bias]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    max_epochs = min(EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n))
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, dv, dw, dbias = loss_and_grad(v, w, bias, Xb, yb, l2)
            t += 1
            adam_step(params, [dv, dw, dbias], states, lr, t)
    # write weights
    # format: magic, d, k, C, then v (d*65*k), w (C*d*65), bias (C) all float32 little-endian
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, k, C)
    out += v.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 16 || C != 65 || k <= 0 || k > 32) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 65 * k + (long)C * d * 65 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *v = (const float *)(hd + 4);
    const float *w = v + (long)d * 65 * k;
    const float *bias = w + (long)C * d * 65;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(sizeof(float) * k);
    float *Vx = malloc(sizeof(float) * d * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        // gather Vx[j] = v[j, xi[j], :]
        for (int j = 0; j < d; j++) {
            const float *src = v + ((long)j * 65 + xi[j]) * k;
            memcpy(Vx + j * k, src, sizeof(float) * k);
        }
        // sum_vec = sum_j Vx[j]
        memset(sum_vec, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < k; f++) sum_vec[f] += Vx[j * k + f];
        }
        // inter = 0.5 * (|sum_vec|^2 - sum_j |Vx[j]|^2)
        float sq_sum = 0.0f, sum_sq = 0.0f;
        for (int f = 0; f < k; f++) sq_sum += sum_vec[f] * sum_vec[f];
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < k; f++) {
                float val = Vx[j * k + f];
                sum_sq += val * val;
            }
        }
        float inter = 0.5f * (sq_sum - sum_sq);
        // scores = bias + sum_j w[c, j, xi[j]] + inter
        for (int c = 0; c < C; c++) scores[c] = bias[c] + inter;
        for (int j = 0; j < d; j++) {
            const float *w_j = w + ((long)c * d + j) * 65; // wait, w layout: C * d * 65
            // Actually w is (C, d, 65) contiguous. For each class c, we need w[c, j, xi[j]].
            // We'll loop over c inside j for cache? But C=65 small. Let's do c outer.
        }
        // Better: loop over c outer, j inner.
        for (int c = 0; c < C; c++) {
            float s = bias[c] + inter;
            for (int j = 0; j < d; j++) {
                s += w[((long)c * d + j) * 65 + xi[j]];
            }
            scores[c] = s;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```