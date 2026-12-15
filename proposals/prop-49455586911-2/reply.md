```hypothesis
The label-emb-linear family learns a dense embedding vector for every possible byte value of each feature (treating ordinal and categorical uniformly), sums the 14 embeddings, and applies a linear classifier. This captures non-linear feature interactions and category similarities that one-hot linear regression misses, while keeping inference extremely cheap (only 14 embedding lookups and a tiny matmul). We expect it to surpass label-linear's 0.8524 dev accuracy at lower CPU cost. If dev accuracy ≤ 0.8524, the hypothesis fails.
```
```python
"""label-emb-linear: embedding-based linear model for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters (embedding dim D, learning rate) chosen on last 20% of train.in,
then final model trained on all data. Exported as per-feature embedding tables + linear head."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
L2 = 1e-4
D_GRID = [4, 8, 16]
LR_GRID = [0.01, 0.005]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, C, D, rng):
    emb = [rng.normal(0, 1.0 / math.sqrt(D), (256, D)).astype(np.float32) for _ in range(d)]
    W = rng.normal(0, 1.0 / math.sqrt(D), (D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    return emb, W, b


def adam_step(params, grads, states, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    for p, g, (m, v) in zip(params, grads, states):
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_model(X, y, d, C, D, lr, epochs, rng):
    n = X.shape[0]
    emb, W, b = init_params(d, C, D, rng)
    params = emb + [W, b]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)
            # forward
            h = np.zeros((bs, D), np.float32)
            for j in range(d):
                h += emb[j][xb[:, j]]
            logits = h @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs
            # gradients
            grad_W = h.T @ probs + L2 * W
            grad_b = probs.sum(0) + L2 * b
            dh = probs @ W.T
            grad_emb = [np.zeros_like(e) for e in emb]
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], dh)
                grad_emb[j] += L2 * emb[j]
            grads = grad_emb + [grad_W, grad_b]
            t += 1
            adam_step(params, grads, states, lr, t)
    return emb, W, b


def evaluate(X, y, emb, W, b, d, C, D):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        xb, yb = X[s:s + BATCH], y[s:s + BATCH]
        h = np.zeros((len(yb), D), np.float32)
        for j in range(d):
            h += emb[j][xb[:, j]]
        logits = h @ W + b
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_tr, y_tr = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_emb = best_W = best_b = None
    best_D = best_lr = None

    for D in D_GRID:
        for lr in LR_GRID:
            emb, W, b = train_model(X_tr, y_tr, d, C, D, lr, EPOCHS_TUNE, rng)
            acc = evaluate(X_tune, y_tune, emb, W, b, d, C, D)
            if acc > best_acc:
                best_acc = acc
                best_D, best_lr = D, lr
                best_emb, best_W, best_b = [e.copy() for e in emb], W.copy(), b.copy()

    # final training on all data
    emb, W, b = train_model(X, y, d, C, best_D, best_lr, EPOCHS_FULL, rng)

    magic = 0x454D424C  # "EMBL"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, best_D, C))
        for e in emb:
            f.write(e.astype("<f4").tobytes())
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```
```c
/* label-emb-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class index).
 * Weights format: magic(0x454D424C), d, D, C (int32 each),
 *   then d embedding tables [256 x D] (float32, row-major),
 *   then W [D x C] (float32), then b [C] (float32). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 14 || C != 2 || D <= 0 || D > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(D, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) h[u] += row[u];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < D; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            for (int c = 0; c < C; c++) scores[c] += hu * W[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```