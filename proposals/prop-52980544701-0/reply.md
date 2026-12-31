```hypothesis
Family: label-dct. Compute the first K DCT-II coefficients of each 64-sample window and train a linear classifier (logistic regression) on them. Since the data are noisy sinusoids, their energy concentrates in low-frequency DCT coefficients, while anomalies (spikes, level shifts, frequency changes) perturb specific coefficients. This should yield higher accuracy than the raw-byte linear model at similar CPU cost (a 64×K matrix multiply plus a K×2 linear layer). If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
"""label-dct: DCT feature extractor + linear classifier for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [8, 16, 32, 64]  # tuned on last 20% of train.in
MAGIC = 0x4443544C  # "DCTL"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(n):
    """Return orthogonal DCT-II matrix of size n x n (float64)."""
    k = np.arange(n).reshape(-1, 1)
    n_idx = np.arange(n).reshape(1, -1)
    mat = np.cos(np.pi * k * (n_idx + 0.5) / n)
    mat[0] *= 1.0 / np.sqrt(2.0)
    mat *= np.sqrt(2.0 / n)
    return mat


def train_logistic(Z, y, K, C, seed):
    """Train logistic regression with Adam, return W (K x C), b (C)."""
    rng = np.random.default_rng(seed)
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    S = Z @ W + b
    pred = S.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # Precompute full DCT matrix (d x d)
    DCT_full = dct_matrix(d).astype(np.float32)  # d x d

    best_K, best_acc, best_W, best_b = None, -1.0, None, None
    for K in CANDIDATE_K:
        DCT_K = DCT_full[:K]  # K x d
        Z_train = (X_train.astype(np.float32) @ DCT_K.T)  # n_train x K
        Z_tune = (X_tune.astype(np.float32) @ DCT_K.T)    # n_tune x K
        W, b = train_logistic(Z_train, y_train, K, C, SEED)
        acc = evaluate(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc, best_K, best_W, best_b = acc, K, W, b

    # Retrain on all data with best_K
    DCT_best = DCT_full[:best_K]
    Z_all = (X.astype(np.float32) @ DCT_best.T)
    best_W, best_b = train_logistic(Z_all, y, best_K, C, SEED)

    # Save weights
    # Format: magic, d, K, C (int32); DCT (K x d float32); W (K x C float32); b (C float32)
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += DCT_best.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x4443544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * ((long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *DCT = (const float *)(hd + 4);
    const float *W = DCT + (long)K * d;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * K);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z = DCT * x
        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *row = DCT + (long)u * d;
            for (int j = 0; j < d; j++) sum += row[j] * (float)xi[j];
            z[u] = sum;
        }

        // s = z * W + b
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int u = 0; u < K; u++) {
            float zu = z[u];
            const float *wcol = W + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += zu * wcol[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```