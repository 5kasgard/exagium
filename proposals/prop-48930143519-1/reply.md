```hypothesis
A two-hidden-layer MLP with per-position byte embeddings (label-mlp2) captures longer-range character
dependencies better than n-gram smoothing. With 64-unit layers it should exceed Kneser-Ney's 0.5157 dev
accuracy while staying near 15k Ir/item. Failure: if dev accuracy ≤0.5157 or Ir/item >25k.
```

```python
"""Two-hidden-layer MLP with per-position embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, Adam + L2, early-stop on last 20% tuning split."""
import json, math, struct, sys

import numpy as np

E, H1, H2 = 64, 64, 64
SEED, LR, L2, BATCH, MAX_EPOCHS, PATIENCE = 1, 1e-3, 1e-4, 64, 200, 10
MAGIC = 0x4D4C5032  # "MLP2"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    tune_n = n // 5
    train_n = n - tune_n
    X_tr, y_tr = X[:train_n], y[:train_n]
    X_tu, y_tu = X[train_n:], y[train_n:]

    # Build per-position one-hot encoders (categorical)
    enc = []
    for j in range(d):
        vals = np.unique(X[:, j])
        E_mat = np.zeros((256, len(vals)), np.float32)
        E_mat[vals, np.arange(len(vals))] = 1.0
        enc.append(E_mat)

    rng = np.random.default_rng(SEED)
    # Parameters
    T = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (E, H1)) * math.sqrt(6.0 / E)).astype(np.float32); b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32); b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32); b3 = np.zeros(C, np.float32)
    params = [T, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        n_b = X_batch.shape[0]
        acc = np.zeros((n_b, E), np.float32)
        for j in range(d):
            acc += T[j, X_batch[:, j]]
        h1 = np.maximum(acc @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, h2, h1, acc

    def accuracy(X_b, y_b):
        logits = forward(X_b)[0]
        return (logits.argmax(1) == y_b).mean()

    best_acc, best_epoch, wait = -1.0, 0, 0
    best_params = None
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, h2, h1, acc = forward(xb)
            g = softmax_grad(logits, yb)
            # Gradients
            gW3 = h2.T @ g + L2 * W3
            gb3 = g.sum(0)
            gh2 = (g @ W3.T) * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(0)
            gh1 = (gh2 @ W2.T) * (h1 > 0)
            gW1 = acc.T @ gh1 + L2 * W1
            gb1 = gh1.sum(0)
            # Gradient for T: sum over positions
            gT = np.zeros_like(T)
            for j in range(d):
                # gh1 comes from acc, which is sum_j T[j, x_j]
                # So dL/dT[j, x_j] = gh1 for each sample
                np.add.at(gT[j], xb[:, j], gh1)
            gT += L2 * T

            grads = [gT, gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Tune evaluation
        tune_acc = accuracy(X_tu, y_tu)
        if tune_acc > best_acc:
            best_acc, best_epoch, wait = tune_acc, epoch, 0
            best_params = [p.copy() for p in params]
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    print(f"best epoch {best_epoch}, tune acc {best_acc:.4f}", file=sys.stderr)
    T, W1, b1, W2, b2, W3, b3 = best_params

    # Retrain on full data for best_epoch epochs (deterministic)
    rng = np.random.default_rng(SEED)
    params = [T, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h2, h1, acc = forward(xb)
            g = softmax_grad(logits, yb)
            gW3 = h2.T @ g + L2 * W3
            gb3 = g.sum(0)
            gh2 = (g @ W3.T) * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(0)
            gh1 = (gh2 @ W2.T) * (h1 > 0)
            gW1 = acc.T @ gh1 + L2 * W1
            gb1 = gh1.sum(0)
            gT = np.zeros_like(T)
            for j in range(d):
                np.add.at(gT[j], xb[:, j], gh1)
            gT += L2 * T
            grads = [gT, gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T, W1, b1, W2, b2, W3, b3 = params

    # Write weights
    out = struct.pack("<5i", MAGIC, d, E, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP with per-position embeddings: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * E
        + 4L * (E * H1 + H1 + H1 * H2 + H2 + H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *W1 = T + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *out = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(acc, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) acc[e] += t[e];
        }
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += acc[e] * W1[(long)e * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            out[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out[c] > out[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```