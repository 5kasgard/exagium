```hypothesis
We propose "label-emblinear": a per-position embedding model followed by a linear layer.
Each of the 16 context bytes gets a learned 256×D embedding (D=16 default, tuned on last 20% of train).
The 16·D concatenated embeddings are fed to a linear classifier (weights 16·D×65 + bias).
This factorizes the 16·256×65 one-hot linear model (≈266k params) into 16·256·D + 16·D·65 (≈82k for D=16),
capturing character similarities and reducing overfitting. It should beat label-linear (0.3375) on dev.
If embeddings learn no useful structure, accuracy will match or fall below label-linear.
```

```python
"""label-emblinear: per-position embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 50
CANDIDATE_D = [8, 16, 32, 64]  # embedding dimensions to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, D, rng):
    # embeddings: list of d arrays (256, D)
    emb = [rng.normal(0, 1.0/math.sqrt(D), (256, D)).astype(np.float32) for _ in range(d)]
    W = rng.normal(0, 1.0/math.sqrt(d*D), (d*D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    return emb, W, b

def forward(emb, W, b, X_batch):
    # X_batch: (batch, d) uint8
    batch, d = X_batch.shape
    D = emb[0].shape[1]
    cat = np.zeros((batch, d*D), np.float32)
    for j in range(d):
        cat[:, j*D:(j+1)*D] = emb[j][X_batch[:, j]]
    scores = cat @ W + b
    return scores, cat

def backward(emb, W, b, cat, X_batch, y_batch, probs):
    # probs: (batch, C) softmax probabilities, already subtracted 1 at true class and divided by batch
    batch, d = X_batch.shape
    D = emb[0].shape[1]
    C = W.shape[1]
    # gradient for W and b
    grad_W = cat.T @ probs + L2 * W
    grad_b = probs.sum(axis=0)
    # gradient for cat
    grad_cat = probs @ W.T  # (batch, d*D)
    # gradient for embeddings
    grad_emb = [np.zeros_like(e) for e in emb]
    for j in range(d):
        idx = X_batch[:, j]
        slice_grad = grad_cat[:, j*D:(j+1)*D]
        np.add.at(grad_emb[j], idx, slice_grad)
    grad_emb = [g + L2 * e for g, e in zip(grad_emb, emb)]
    return grad_emb, grad_W, grad_b

def adam_update(params, grads, states, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = states[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_epoch(emb, W, b, states, X, y, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    t = 0
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        Xb, yb = X[idx], y[idx]
        scores, cat = forward(emb, W, b, Xb)
        # softmax and cross-entropy gradient
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        probs /= len(yb)
        grad_emb, grad_W, grad_b = backward(emb, W, b, cat, Xb, yb, probs)
        t += 1
        adam_update([*emb, W, b], [*grad_emb, grad_W, grad_b], states, t)
    return t

def evaluate(emb, W, b, X, y):
    scores, _ = forward(emb, W, b, X)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def pack_weights(d, C, D, emb, W, b):
    # magic 0x454D424C ('LMBE' little-endian)
    header = struct.pack("<4i", 0x454D424C, d, C, D)
    body = b"".join(e.astype("<f4").tobytes() for e in emb)
    body += W.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_D, best_acc = None, -1.0
    for D in CANDIDATE_D:
        emb, W, b = init_params(d, C, D, rng)
        params = [*emb, W, b]
        states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        for _ in range(EPOCHS_TUNE):
            train_epoch(emb, W, b, states, train_X, train_y, rng)
        acc = evaluate(emb, W, b, tune_X, tune_y)
        if acc > best_acc:
            best_acc, best_D = acc, D

    # final training on full data
    emb, W, b = init_params(d, C, best_D, rng)
    params = [*emb, W, b]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for _ in range(EPOCHS_FULL):
        train_epoch(emb, W, b, states, X, y, rng)

    open(sys.argv[4], "wb").write(pack_weights(d, C, best_D, emb, W, b))

if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* concatenate embeddings */
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * D;
            float *dst = cat + j * D;
            memcpy(dst, src, D * sizeof(float));
        }
        /* linear layer: scores = cat @ W + b */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int idx = 0; idx < d * D; idx++) {
            float v = cat[idx];
            if (v == 0.0f) continue;
            const float *wcol = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += v * wcol[c];
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```