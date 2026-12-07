```hypothesis
Family: label-poly2 (quadratic polynomial features on z-scored pixels).
Why: Optdigits 8x8 pixels have strong local correlations; pairwise products capture stroke intersections and curvature that linear models miss. With 64 inputs, 2016 quadratic features add only ~20k multiply-adds per item at inference, keeping CPU cost near label-linear while increasing capacity.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 8685 (label-mlp16).
```
```python
import json, math, struct, sys

import numpy as np

LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore(X, mu=None, sd=None):
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def make_quadratic(Z):
    n, d = Z.shape
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    Q = np.empty((n, len(pairs)), dtype=np.float32)
    for idx, (j, k) in enumerate(pairs):
        Q[:, idx] = Z[:, j] * Z[:, k]
    return Q, pairs


def train_lr(X, y, C, lr, l2, rng, epochs, batch):
    n, k = X.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = x.T @ grad + l2 * W
            gb = grad.sum(axis=0)
            t += 1
            for p, gp, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9
                m += 0.1 * gp
                v *= 0.999
                v += 0.001 * gp * gp
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(X, y, W, b):
    logits = X @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    split = int(n * 0.8)
    X_train_part, X_tune = X_bytes[:split], X_bytes[split:]
    y_train_part, y_tune = y[:split], y[split:]

    best_acc = -1
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    best_mu = None
    best_sd = None
    best_W = None
    best_b = None

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    for lr in LR_GRID:
        for l2 in L2_GRID:
            X_train_f = X_train_part.astype(np.float32)
            Z_train, mu, sd = zscore(X_train_f)
            Z_tune, _, _ = zscore(X_tune.astype(np.float32), mu, sd)

            Q_train, pairs = make_quadratic(Z_train)
            Q_tune, _ = make_quadratic(Z_tune)

            X_all_train = np.hstack([Z_train, Q_train]).astype(np.float32)
            X_all_tune = np.hstack([Z_tune, Q_tune]).astype(np.float32)

            W, b = train_lr(X_all_train, y_train_part, C, lr, l2, rng, epochs, BATCH)

            acc = accuracy(X_all_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2
                best_mu = mu
                best_sd = sd
                best_W = W.copy()
                best_b = b.copy()

    X_full_f = X_bytes.astype(np.float32)
    Z_full, mu_full, sd_full = zscore(X_full_f)
    Q_full, pairs_full = make_quadratic(Z_full)
    X_all_full = np.hstack([Z_full, Q_full]).astype(np.float32)

    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_final = np.random.default_rng(SEED)
    W_final, b_final = train_lr(X_all_full, y, C, best_lr, best_l2, rng_final, epochs_full, BATCH)

    n_quad = len(pairs_full)
    magic = 0x324C4F50
    hdr = struct.pack("<4i", magic, d, n_quad, C)
    out = hdr
    out += best_mu.astype("<f4").tobytes()
    out += best_sd.astype("<f4").tobytes()
    out += best_W[:d].astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    out += best_W[d:].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x324C4F50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_quad = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*d*C + 4L*C + 4L*n_quad*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mu = (float *)(hd + 4);
    float *sd = mu + d;
    float *W1 = sd + d;
    float *b = W1 + (long)d * C;
    float *W2 = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *acc = malloc(sizeof(float) * C);
    float *inv_sd = malloc(sizeof(float) * d);
    for (int j = 0; j < d; j++) inv_sd[j] = 1.0f / sd[j];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) * inv_sd[j];
        }

        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w1j = W1 + (long)j * C;
            for (int c = 0; c < C; c++) acc[c] += zj * w1j[c];
        }

        int idx = 0;
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int k = j + 1; k < d; k++) {
                float prod = zj * z[k];
                const float *w2 = W2 + (long)idx * C;
                for (int c = 0; c < C; c++) acc[c] += prod * w2[c];
                idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```