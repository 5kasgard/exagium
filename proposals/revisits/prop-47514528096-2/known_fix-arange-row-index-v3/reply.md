```hypothesis
Family: label-emb-linear (per-feature value embeddings + linear classifier).
Why: The adult dataset has 14 byte-sized features (mix of ordinal and categorical). A linear model on one-hot encodings (label-linear) ignores relationships between categories. Learning a small dense embedding per feature value (size D) lets the model capture similarities and interactions, then a single linear layer on the concatenated embeddings (14*D) classifies. This adds minimal inference cost (14*D lookups + 14*D*2 multiply-adds) and can be tuned on the 20% tuning split. Expected: dev accuracy > 0.8524 (label-linear) with Ir/item ≤ 1000. Failure: accuracy ≤ 0.8524 or Ir/item > 1000.
```

```python
"""label-emb-linear: per-feature value embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters (embedding dim D, lr, epochs) chosen on last 20% of train.in (tuning split),
then retrained on all train.in. Exports weights as:
  int32 magic 0x454D424C, d, D, C; float32 emb[d][256][D], W[d*D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
D_CANDIDATES = [2, 4, 8, 16]
LR_CANDIDATES = [0.03]
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
BATCH = 64
L2 = 1e-4
SAMPLES_PER_EPOCH = 600000  # not used directly, we use epochs

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_loop(X, y, d, D, C, rng, lr, epochs, batch, l2):
    n = X.shape[0]
    # params: emb (d,256,D), W (d*D, C), b (C,)
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    W = (rng.uniform(-1, 1, (d * D, C)) * math.sqrt(6.0 / (d * D + C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # forward
            # embeddings: (batch, d, D)
            e = emb[np.arange(d), xb.T].transpose(1, 0, 2)  # (batch, d, D)
            flat = e.reshape(batch, d * D)                 # (batch, d*D)
            logits = flat @ W + b                          # (batch, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch), yb] -= 1.0
            grad_logits = (probs / batch).astype(np.float32)  # (batch, C)
            # gradients
            grad_W = flat.T @ grad_logits + l2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ W.T                     # (batch, d*D)
            grad_e = grad_flat.reshape(batch, d, D)           # (batch, d, D)
            # accumulate grad_emb
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, (np.arange(d), xb.T), grad_e.transpose(1, 0, 2))
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(X, y, params):
    emb, W, b = params
    n = X.shape[0]
    e = emb[np.arange(emb.shape[0]), X.T].transpose(1, 0, 2)
    flat = e.reshape(n, -1)
    logits = flat @ W + b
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
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_D = D_CANDIDATES[0]
    best_lr = LR_CANDIDATES[0]
    for D in D_CANDIDATES:
        for lr in LR_CANDIDATES:
            params = train_loop(X_tr, y_tr, d, D, C, rng, lr, EPOCHS_TUNE, BATCH, L2)
            acc = accuracy(X_tune, y_tune, params)
            if acc > best_acc:
                best_acc = acc
                best_D = D
                best_lr = lr
    # retrain on full data
    params = train_loop(X, y, d, best_D, C, rng, best_lr, EPOCHS_FULL, BATCH, L2)
    emb, W, b = params
    # write weights.bin
    magic = 0x454D424C  # "EMBL"
    out = struct.pack("<4i", magic, d, best_D, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax).
 * Weights format: int32 magic(0x454D424C), d, D, C; float32 emb[d][256][D], W[d*D][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(flat + (long)j * D, e, sizeof(float) * D);
        }
        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int idx = 0; idx < d * D; idx++) {
            float f = flat[idx];
            if (f == 0.0f) continue;
            for (int c = 0; c < C; c++) scores[c] += f * W[(long)idx * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```