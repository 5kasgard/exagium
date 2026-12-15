```hypothesis
Family: label-targetenc (target encoding + linear model). 
Why: Adult has high-cardinality categorical features (occupation, native-country, etc.). Target encoding compresses each category into a single predictive float (smoothed mean of the target), giving the linear model a strong prior without the parameter explosion of one-hot. Inference cost is identical to label-linear (same lookup-table format). 
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) then target encoding adds no value over one-hot for this task.
```

```python
"""Target encoding + linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format identical to label-linear (magic 0x54424C31, H=0)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
ALPHA_CANDIDATES = [0.1, 1.0, 10.0, 100.0]  # smoothing for target encoding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def target_encode(col, y, alpha, global_mean):
    """col: uint8 array, y: int64 array. Returns float32[256]."""
    counts = np.bincount(col, minlength=256).astype(np.float64)
    sums = np.bincount(col, weights=y, minlength=256)
    enc = (sums + alpha * global_mean) / (counts + alpha)
    return enc.astype(np.float32)


def zscore_params(col):
    mu = col.mean()
    sd = col.std()
    if sd == 0:
        sd = 1.0
    return np.float32(mu), np.float32(sd)


def train_logistic(X, y, C, rng):
    """X: (n, k) float32, y: (n,) int64. Returns W (k, C) float32, b (C) float32."""
    n, k = X.shape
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
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params[0], params[1]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Split: last 20% in file order for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    tr_idx = np.arange(split)
    tu_idx = np.arange(split, n)

    best_alpha = ALPHA_CANDIDATES[0]
    best_acc = -1.0

    for alpha in ALPHA_CANDIDATES:
        # Compute encodings on training portion
        encoders = []
        for j, t in enumerate(types):
            col_tr = X[tr_idx, j]
            if t == "categorical":
                gm = y[tr_idx].mean()
                enc = target_encode(col_tr, y[tr_idx], alpha, gm)
                encoders.append(("cat", enc))
            else:
                mu, sd = zscore_params(col_tr.astype(np.float64))
                encoders.append(("ord", (mu, sd)))

        # Transform both sets
        def transform(X_subset):
            Z = np.empty((X_subset.shape[0], d), dtype=np.float32)
            for j, (kind, param) in enumerate(encoders):
                if kind == "cat":
                    Z[:, j] = param[X_subset[:, j]]
                else:
                    mu, sd = param
                    Z[:, j] = (X_subset[:, j].astype(np.float32) - mu) / sd
            return Z

        Z_tr = transform(X[tr_idx])
        Z_tu = transform(X[tu_idx])

        # Train on tr, evaluate on tu
        W, b = train_logistic(Z_tr, y[tr_idx], C, rng)
        logits = Z_tu @ W + b
        pred = logits.argmax(axis=1)
        acc = (pred == y[tu_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on all data with best_alpha
    encoders = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "categorical":
            gm = y.mean()
            enc = target_encode(col, y, best_alpha, gm)
            encoders.append(("cat", enc))
        else:
            mu, sd = zscore_params(col.astype(np.float64))
            encoders.append(("ord", (mu, sd)))

    Z = np.empty((n, d), dtype=np.float32)
    for j, (kind, param) in enumerate(encoders):
        if kind == "cat":
            Z[:, j] = param[X[:, j]]
        else:
            mu, sd = param
            Z[:, j] = (X[:, j].astype(np.float32) - mu) / sd

    W, b = train_logistic(Z, y, C, rng)

    # Build per-byte lookup tables T[j][v][c] = transform_j(v) * W[j, c]
    T = np.empty((d, 256, C), dtype=np.float32)
    for j, (kind, param) in enumerate(encoders):
        if kind == "cat":
            for v in range(256):
                T[j, v, :] = param[v] * W[j, :]
        else:
            mu, sd = param
            for v in range(256):
                z = (v - mu) / sd
                T[j, v, :] = z * W[j, :]

    # Pack weights: magic, d, H=0, C; then T (d*256*C floats), then b (C floats)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```