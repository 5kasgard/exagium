```hypothesis
We propose a new family "label-rff" using Random Fourier Features to approximate an RBF kernel, followed by a linear classifier. This should capture non-linearities better than linear models while keeping inference fast via a fixed random projection and cosine features. On optdigits, RBF SVMs are known to achieve >98% accuracy; RFF with a few hundred features can approach that with much lower inference cost than GBDT or kNN. If dev accuracy is below 0.9791 or instructions per item exceed 41743, the approach fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning
D_LIST = [64, 128, 256, 512]
GAMMA_LIST = [0.1, 0.5, 1.0, 2.0]
REG_LIST = [1e-4, 1e-3, 1e-2]
SEED = 1
LR, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def rff_features(X, W, b, D):
    """X: (n, d) float32, W: (D, d), b: (D,) -> (n, D) float32"""
    Z = X @ W.T + b  # (n, D)
    np.cos(Z, out=Z)
    Z *= math.sqrt(2.0 / D)
    return Z

def train_linear(Z, y, C, reg, rng):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + reg * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def eval_linear(Z, y, W, b):
    S = Z @ W + b
    pred = np.argmax(S, axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # Normalization on training portion
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_n = (X_train - mean) / std
    X_tune_n = (X_tune - mean) / std

    rng = np.random.default_rng(SEED)
    rng_train = np.random.default_rng(123)  # fixed seed for linear training

    best_acc = -1.0
    best_hp = None
    best_W_rff = best_b_rff = None
    best_W2 = best_b2 = None

    for D in D_LIST:
        for gamma in GAMMA_LIST:
            for reg in REG_LIST:
                # Deterministic RFF parameters per hyperparameter
                hp_seed = (D << 20) ^ (int(gamma * 1000) << 10) ^ int(reg * 10000)
                rng_hp = np.random.default_rng(hp_seed & 0xffffffff)
                W_rff = rng_hp.normal(0, math.sqrt(gamma), (D, d)).astype(np.float32)
                b_rff = rng_hp.uniform(0, 2 * math.pi, D).astype(np.float32)

                Z_train = rff_features(X_train_n.astype(np.float32), W_rff, b_rff, D)
                Z_tune = rff_features(X_tune_n.astype(np.float32), W_rff, b_rff, D)

                W2, b2 = train_linear(Z_train, y_train, C, reg, rng_train)
                acc = eval_linear(Z_tune, y_tune, W2, b2)
                if acc > best_acc:
                    best_acc = acc
                    best_hp = (D, gamma, reg)
                    best_W_rff, best_b_rff = W_rff.copy(), b_rff.copy()
                    best_W2, best_b2 = W2.copy(), b2.copy()

    # Retrain on full training set with best hyperparameters
    D, gamma, reg = best_hp
    hp_seed = (D << 20) ^ (int(gamma * 1000) << 10) ^ int(reg * 10000)
    rng_hp = np.random.default_rng(hp_seed & 0xffffffff)
    W_rff = rng_hp.normal(0, math.sqrt(gamma), (D, d)).astype(np.float32)
    b_rff = rng_hp.uniform(0, 2 * math.pi, D).astype(np.float32)

    # Recompute normalization on full training set
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = (X - mean_full) / std_full

    Z_full = rff_features(X_full_n.astype(np.float32), W_rff, b_rff, D)
    W2, b2 = train_linear(Z_full, y, C, reg, rng_train)

    # Write weights.bin
    # Magic: 0x52464631 (RFF1), then d, D, C
    header = struct.pack("<4i", 0x52464631, d, D, C)
    out = bytearray(header)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Fourier Features + Linear classifier for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W_rff = std + d;
    const float *b_rff = W_rff + (long)D * d;
    const float *W2 = b_rff + D;
    const float *b2 = W2 + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(sizeof(float) * D);
    float *cosz = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute RFF projection
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *w = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) {
                float xn = (xi[j] - mean[j]) / std[j];
                sum += w[j] * xn;
            }
            z[u] = sum;
        }
        // Cosine features
        for (int u = 0; u < D; u++) cosz[u] = cosf(z[u]) * scale;

        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int u = 0; u < D; u++) {
            float h = cosz[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += h * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(z); free(cosz); free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```