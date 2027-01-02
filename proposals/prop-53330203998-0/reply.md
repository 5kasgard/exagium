```hypothesis
We propose "label-poly2", a polynomial logistic regression with degree-2 feature expansion. The optdigits dataset has 64 pixel-count features with non-linear decision boundaries; polynomial features capture pairwise interactions. This family should achieve accuracy >0.979 (beating label-gbdt) with lower inference cost (around 20k-30k instructions/item) because the model is a simple linear layer on 2144 features, avoiding tree traversal or neighbor search. If dev accuracy is <=0.979 or cost exceeds 41743 Ir/item, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters for final training (will be tuned on the last 20% of train.in)
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]

MAGIC = 0x504F4C32  # "POL2"
D = 64 + 64 * 65 // 2  # 2144


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, D) float32 polynomial features degree 2."""
    n = X_uint8.shape[0]
    X = X_uint8.astype(np.float32) / 16.0  # normalize to [0,1]
    feat = np.empty((n, D), dtype=np.float32)
    feat[:, :64] = X
    col = 64
    for i in range(64):
        for j in range(i, 64):
            feat[:, col] = X[:, i] * X[:, j]
            col += 1
    return feat


def train_model(Z, y, C, lr, l2, rng, epochs, batch, verbose=False):
    n, k = Z.shape
    # Xavier initialization
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    scores = Z @ W + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (by file order)
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    Z_train = expand(X_train)
    Z_tune = expand(X_tune)

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_model(Z_train, y_train, C, lr, l2, rng, MAX_EPOCHS, BATCH)
            acc = accuracy(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # Retrain on all data with best hyperparameters
    Z_all = expand(X)
    W, b = train_model(Z_all, y, C, best_lr, best_l2, rng, MAX_EPOCHS, BATCH)

    # Write weights.bin: magic, d, D, C; then W (D*C floats), b (C floats) as little-endian float32
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: one byte class 0..9. */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || D != 2144 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize to [0,1] and compute polynomial features */
        for (int j = 0; j < d; j++) feat[j] = xi[j] / 16.0f;
        int col = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                feat[col++] = feat[i1] * feat[i2];
            }
        }

        /* compute scores = b + feat @ W */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < D; j++) {
            float f = feat[j];
            const float *wcol = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += f * wcol[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat);
    free(scores);
    if (x) free(x);
    return 0;
}
```