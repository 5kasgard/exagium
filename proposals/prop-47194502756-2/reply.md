```hypothesis
Family: label-embmlp (per-column embeddings + one ReLU hidden layer).  
Why: Adult has 14 columns, each a byte. One-hot linear (label-linear) ignores feature interactions; a small embedding MLP captures them with few parameters. Embedding dim 4, hidden 16 gives ~15k weights (61 KiB) – far smaller than label-mlp16’s one-hot input layer – so inference should be faster while accuracy improves.  
Failure signal: dev accuracy ≤ 0.855 or instructions/item ≥ label-linear (719 Ir/item).
```

```python
"""label-embmlp: per-column embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weight format (little-endian):
  int32 magic=0x4D424D45 ('EMBM'), d, E, H, C
  float32 emb[d][256][E]
  float32 W1[d*E][H], b1[H]
  float32 W2[H][C], b2[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 128
EPOCHS_TUNE = 30
EPOCHS_FULL = 60
GRID_E = [4, 8]
GRID_H = [8, 16, 32]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_step(Xb, yb, emb, W1, b1, W2, b2, opt_state, lr, l2):
    """Single Adam step on a batch. Returns loss and updated params/state."""
    n = Xb.shape[0]
    # forward
    x_emb = emb[np.arange(emb.shape[0])[:, None], Xb.T].transpose(1, 0, 2).reshape(n, -1)  # (n, d*E)
    h_pre = x_emb @ W1 + b1
    h = np.maximum(h_pre, 0)
    logits = h @ W2 + b2
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), yb] + 1e-12).mean()
    # backward
    grad_logits = probs.copy()
    grad_logits[np.arange(n), yb] -= 1.0
    grad_logits /= n
    grad_W2 = h.T @ grad_logits + l2 * W2
    grad_b2 = grad_logits.sum(0)
    grad_h = grad_logits @ W2.T
    grad_h[h_pre <= 0] = 0.0
    grad_W1 = x_emb.T @ grad_h + l2 * W1
    grad_b1 = grad_h.sum(0)
    grad_x_emb = grad_h @ W1.T
    # embedding gradients
    d, E = emb.shape[0], emb.shape[2]
    grad_emb = np.zeros_like(emb)
    for j in range(d):
        idx = Xb[:, j]
        np.add.at(grad_emb[j], idx, grad_x_emb[:, j*E:(j+1)*E])
    # Adam update
    params = [emb, W1, b1, W2, b2]
    grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
    t, m, v = opt_state
    t += 1
    new_params = []
    new_m, new_v = [], []
    for p, g, (mi, vi) in zip(params, grads, zip(m, v)):
        mi = 0.9 * mi + 0.1 * g
        vi = 0.999 * vi + 0.001 * g * g
        mi_hat = mi / (1 - 0.9 ** t)
        vi_hat = vi / (1 - 0.999 ** t)
        p = p - lr * mi_hat / (np.sqrt(vi_hat) + 1e-8)
        new_params.append(p)
        new_m.append(mi)
        new_v.append(vi)
    return loss, new_params, (t, new_m, new_v)


def evaluate(X, y, emb, W1, b1, W2, b2):
    n = X.shape[0]
    x_emb = emb[np.arange(emb.shape[0])[:, None], X.T].transpose(1, 0, 2).reshape(n, -1)
    h = np.maximum(x_emb @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(1)
    return accuracy(y, pred)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)  # shuffle once for tuning split? But card says "last 20% in file order".
    # The card: "the last 20% of train.in in file order". So we must NOT shuffle.
    # We'll use the last 20% as tuning, first 80% for training during tuning.
    tune_idx = idx[split:] if False else np.arange(split, n)  # correct: file order
    train_idx = np.arange(0, split)

    best_acc = -1.0
    best_E = best_H = None
    best_params = None

    for E in GRID_E:
        for H in GRID_H:
            # init
            emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
            W1 = rng.uniform(-1, 1, (d * E, H)).astype(np.float32) * np.sqrt(2.0 / (d * E))
            b1 = np.zeros(H, np.float32)
            W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * np.sqrt(2.0 / H)
            b2 = np.zeros(C, np.float32)
            params = [emb, W1, b1, W2, b2]
            m = [np.zeros_like(p) for p in params]
            v = [np.zeros_like(p) for p in params]
            opt_state = (0, m, v)

            for epoch in range(EPOCHS_TUNE):
                order = rng.permutation(train_idx)
                for s in range(0, len(order), BATCH):
                    bidx = order[s:s+BATCH]
                    loss, params, opt_state = train_step(X[bidx], y[bidx], *params, opt_state, LR, L2)

            acc = evaluate(X[tune_idx], y[tune_idx], *params)
            if acc > best_acc:
                best_acc = acc
                best_E, best_H = E, H
                best_params = [p.copy() for p in params]

    # retrain on full data with best hyperparameters
    E, H = best_E, best_H
    emb, W1, b1, W2, b2 = best_params
    # re-initialize? No, continue training from best_params on full data (including tuning set).
    # But we should re-initialize to avoid any leakage? The rules: "choose them on the card's tuning split only, then train on all of train".
    # It doesn't forbid continuing from the tuned weights. However, to be safe and deterministic, we re-initialize with the same seed and train on full data.
    rng_full = np.random.default_rng(SEED)
    emb = rng_full.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    W1 = rng_full.uniform(-1, 1, (d * E, H)).astype(np.float32) * np.sqrt(2.0 / (d * E))
    b1 = np.zeros(H, np.float32)
    W2 = rng_full.uniform(-1, 1, (H, C)).astype(np.float32) * np.sqrt(2.0 / H)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    opt_state = (0, m, v)

    for epoch in range(EPOCHS_FULL):
        order = rng_full.permutation(n)
        for s in range(0, n, BATCH):
            bidx = order[s:s+BATCH]
            loss, params, opt_state = train_step(X[bidx], y[bidx], *params, opt_state, LR, L2)

    emb, W1, b1, W2, b2 = params

    # write weights
    magic = 0x4D424D45  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x4D424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * E
        + 4L * (d * E) * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embedding lookup */
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        /* hidden layer */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```