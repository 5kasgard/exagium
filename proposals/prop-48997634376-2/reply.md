```hypothesis
Family: label-fm (factorization machine with pairwise feature interactions).
Why: Adult has 14 mixed ordinal/categorical features; FM learns low-rank embeddings per feature value, modeling all pairwise interactions efficiently (O(d^2 k) ops). This captures non-linear effects missed by linear models while staying fast (k=4..16). Should beat label-linear accuracy with similar or lower cost.
Failure: If interactions are not predictive or embeddings overfit due to high cardinality (255 bins per ordinal), accuracy may not exceed linear baseline.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_K = [2, 4, 8, 16]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def predict(X, params):
    """Return predicted class indices (0/1) for X."""
    global_bias, linear_weights, embeddings = params
    d, k = embeddings.shape[0], embeddings.shape[2]
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        xi = X[i]
        score = global_bias
        sum_emb = np.zeros(k, dtype=np.float32)
        sum_emb_sq = np.zeros(k, dtype=np.float32)
        for j in range(d):
            v = xi[j]
            score += linear_weights[j, v]
            emb = embeddings[j, v]
            sum_emb += emb
            sum_emb_sq += emb * emb
        interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq)
        score += interaction
        preds[i] = 1 if score > 0 else 0
    return preds


def accuracy(X, y, params):
    return np.mean(predict(X, params) == y)


def train_fm(X, y, k, epochs, rng):
    d = X.shape[1]
    # Initialize parameters
    global_bias = np.float32(0.0)
    linear_weights = np.zeros((d, 256), dtype=np.float32)
    embeddings = rng.normal(0, 1 / math.sqrt(k), size=(d, 256, k)).astype(np.float32)

    params = [global_bias, linear_weights, embeddings]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsize = len(idx)

            # Gather embeddings and linear weights for batch
            emb_batch = np.zeros((bsize, d, k), dtype=np.float32)
            lin_batch = np.zeros((bsize, d), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                emb_batch[:, j, :] = embeddings[j, vals]
                lin_batch[:, j] = linear_weights[j, vals]

            # Forward
            sum_emb = emb_batch.sum(axis=1)          # (bsize, k)
            sum_emb_sq = (emb_batch ** 2).sum(axis=1)
            interaction = 0.5 * ((sum_emb ** 2).sum(axis=1) - sum_emb_sq.sum(axis=1))
            linear = lin_batch.sum(axis=1)
            logit = global_bias + linear + interaction
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = p - yb                             # (bsize,)

            # Backward
            d_global = grad.mean()
            d_linear = np.zeros_like(linear_weights)
            d_emb = np.zeros_like(embeddings)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(d_linear[j], vals, grad)
                for b in range(bsize):
                    v = vals[b]
                    d_emb[j, v] += grad[b] * (sum_emb[b] - emb_batch[b, j])

            # L2 regularization
            d_linear += L2 * linear_weights
            d_emb += L2 * embeddings

            # Adam update
            t += 1
            grads = [d_global, d_linear, d_emb]
            for param, m_i, v_i, gr in zip(params, m, v, grads):
                m_i *= 0.9; m_i += 0.1 * gr
                v_i *= 0.999; v_i += 0.001 * gr * gr
                m_hat = m_i / (1 - 0.9 ** t)
                v_hat = v_i / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_k = None
    best_acc = -1.0
    best_params = None

    # Number of epochs for tuning (same formula as full training)
    tune_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_train.shape[0]))

    for k in CANDIDATE_K:
        params = train_fm(X_train, y_train, k, tune_epochs, rng)
        acc = accuracy(X_val, y_val, params)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_params = params

    # Retrain on full data with best_k
    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_full = np.random.default_rng(SEED)  # reset seed for deterministic final training
    final_params = train_fm(X, y, best_k, full_epochs, rng_full)

    # Save weights
    global_bias, linear_weights, embeddings = final_params
    magic = 0x464D4C31  # "FML1"
    k = best_k
    C = 2
    header = struct.pack("<4i", magic, d, k, C)
    # global_bias (float32), linear_weights (d*256 float32), embeddings (d*256*k float32)
    body = (
        np.array([global_bias], dtype="<f4").tobytes() +
        linear_weights.astype("<f4").tobytes() +
        embeddings.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, k, C; float32 global_bias;
 *   linear_weights[d][256]; embeddings[d][256][k] (all float32, little-endian). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float global_bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = global_bias;
        float sum_emb[64] = {0};
        float sum_emb_sq[64] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < k; f++) interaction += sum_emb[f] * sum_emb[f] - sum_emb_sq[f];
        score += 0.5f * interaction;

        pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```