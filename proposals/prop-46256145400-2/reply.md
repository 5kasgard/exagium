```hypothesis
Family: label-fm (factorization machine with tied embeddings for unigrams and adjacent bigrams).
Why: Character-level language modeling benefits from local pairwise interactions; a rank-E factorization captures these with O(E*(d+C)) parameters and inference cost, sitting between label-linear and label-gbdt in complexity.
Failure: If dev accuracy ≤ 0.3375 (label-linear) or instructions/item ≥ 130k (label-gbdt).
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter search space for embedding size E
E_CANDIDATES = [32, 64, 128]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, C):
    emb, W, b = params
    E = emb.shape[1]
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        xb = X[s:s + BATCH]
        yb = y[s:s + BATCH]
        m = xb.shape[0]
        acc = np.zeros((m, E), dtype=np.float32)
        # unigram sum
        for j in range(16):
            acc += emb[xb[:, j]]
        # bigram element-wise product sum
        for j in range(15):
            acc += emb[xb[:, j]] * emb[xb[:, j + 1]]
        scores = acc @ W + b
        pred = scores.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X, y, C, E, rng, epochs):
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]
            # forward
            acc = np.zeros((m, E), dtype=np.float32)
            for j in range(16):
                acc += emb[xb[:, j]]
            for j in range(15):
                acc += emb[xb[:, j]] * emb[xb[:, j + 1]]
            scores = acc @ W + b
            # softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = probs / m
            # gradients
            grad_W = acc.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum(axis=0)
            grad_acc = grad_scores @ W.T
            # backprop to emb
            grad_emb = np.zeros_like(emb)
            for j in range(16):
                np.add.at(grad_emb, xb[:, j], grad_acc)
            for j in range(15):
                np.add.at(grad_emb, xb[:, j], grad_acc * emb[xb[:, j + 1]])
                np.add.at(grad_emb, xb[:, j + 1], grad_acc * emb[xb[:, j]])
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    n_all = X_all.shape[0]
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    best_E, best_acc = None, -1.0
    for i, E in enumerate(E_CANDIDATES):
        rng = np.random.default_rng(SEED + i)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        params = train_model(X_train, y_train, C, E, rng, epochs)
        acc = accuracy(params, X_val, y_val, C)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # Final training on all data with best_E
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    emb, W, b = train_model(X_all, y_all, C, best_E, rng, epochs)

    # Write weights: magic, d, E, C; then emb[256][E], W[E][C], b[C] (all float32 little-endian)
    magic = 0x464D3132  # "FM12"
    header = struct.pack("<4i", magic, d, best_E, C)
    out = header + emb.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || E < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (256L * E + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + 256L * E;
    const float *b = W + (long)E * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            for (int u = 0; u < E; u++) acc[u] += e[u];
        }
        for (int j = 0; j < d - 1; j++) {
            const float *e1 = emb + (long)xi[j] * E;
            const float *e2 = emb + (long)xi[j + 1] * E;
            for (int u = 0; u < E; u++) acc[u] += e1[u] * e2[u];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < E; u++) {
            const float *w = W + (long)u * C;
            float a = acc[u];
            for (int c = 0; c < C; c++) scores[c] += a * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```