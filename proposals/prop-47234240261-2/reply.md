```hypothesis
Family: label-emb (embedding-based linear model). Each of the 14 columns gets a 256×D embedding table (D=8 chosen on tuning split). Input record → sum 14 embedding vectors → linear layer → 2-class logits. This replaces one-hot linear's high-dimensional sparse dot product with a dense D=8 dot product, capturing category similarities and reducing parameters/inference cost. Expect to match or beat label-linear's 0.8524 accuracy at lower Ir/item. If dev accuracy < 0.85, the family is not worthwhile.
```

```python
"""label-emb: embedding-based linear model for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Chooses embedding dim D on last 20% of train.in, then trains on all train."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 30
D_CANDIDATES = [2, 4, 8, 16]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, D, rng):
    n_tr, d = X_tr.shape
    C = 2
    # embeddings: (d, 256, D)
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X):
        # X: (n, d) uint8
        n = X.shape[0]
        h = np.zeros((n, D), np.float32)
        for j in range(d):
            h += emb[j, X[:, j]]
        logits = h @ W + b
        return logits, h

    def sg(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return (probs / len(y)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, h = forward(Xb)
            g = sg(logits, yb)
            # gradients
            grad_W = h.T @ g + L2 * W
            grad_b = g.sum(0)
            grad_emb = np.zeros_like(emb)
            # backprop through embedding sum
            gh = g @ W.T  # (batch, D)
            for j in range(d):
                np.add.at(grad_emb[j], Xb[:, j], gh)
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # validation accuracy
    logits_va, _ = forward(X_va)
    pred = logits_va.argmax(1)
    return (pred == y_va).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    # split last 20% for tuning
    n = len(X)
    split = n - n // 5
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_D, best_acc, best_params = None, -1.0, None
    for D in D_CANDIDATES:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, D, np.random.default_rng(SEED))
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, params

    # retrain on full data with best_D
    rng = np.random.default_rng(SEED)
    _, best_params = train_eval(X, y, X[:1], y[:1], best_D, rng)  # dummy validation
    emb, W, b = best_params

    # pack weights: magic, d, D, C, then emb[d][256][D], W[D][C], b[C]
    magic = 0x454D424C  # "LMBE" little-endian
    out = struct.pack("<4i", magic, d, best_D, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output: 1 byte class (0 or 1). */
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
    if (C != 2 || D <= 0 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) h[u] += e[u];
        }
        scores[0] = b[0]; scores[1] = b[1];
        for (int u = 0; u < D; u++) {
            float hu = h[u];
            scores[0] += hu * W[u * 2];
            scores[1] += hu * W[u * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```