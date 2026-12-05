```hypothesis
Family: label-fm (Factorization Machine with linear term). The adult data has 14 binned features where pairwise interactions (e.g., education × occupation) matter. A rank-k FM adds O(d*k) parameters and O(d*k) inference cost, capturing interactions a linear model misses. With k=4–8 it should beat label-linear (0.8524) while staying far cheaper than label-gbdt. If dev accuracy ≤ 0.855 the rank is too low or regularization too strong.
```

```python
"""Factorization Machine for tabular label tasks: linear term + low-rank pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D4C31, d, k, C; float32 linear[d][256][C], emb[d][256][k], fm_w[C], bias[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid searched on the tuning split (last 20% of train.in)
GRID = [
    {"k": 4, "lr": 3e-3, "l2": 1e-4},
    {"k": 8, "lr": 3e-3, "l2": 1e-4},
]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 5  # epochs for each grid config on the 80/20 split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, C, k):
    """Compute accuracy on a dataset."""
    linear, emb, fm_w, bias = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        # linear logits
        lin = bias.copy()
        for j in range(d):
            lin += linear[j, xb[:, j], :]
        # FM
        emb_batch = emb[np.arange(d), xb.T, :].transpose(1, 0, 2)  # (B, d, k)
        sum_emb = emb_batch.sum(axis=1)
        sum_sq = (emb_batch ** 2).sum(axis=1)
        fm = 0.5 * ((sum_emb ** 2 - sum_sq).sum(axis=1))
        logits = lin + fm[:, None] * fm_w[None, :]
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X, y, d, C, k, lr, l2, epochs, rng):
    """Train FM on (X,y) for given epochs, return parameters."""
    n = X.shape[0]
    # Initialize parameters
    linear = rng.uniform(-0.01, 0.01, (d, 256, C)).astype(np.float32)
    emb = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    fm_w = rng.uniform(-0.01, 0.01, C).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [linear, emb, fm_w, bias]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = xb.shape[0]
            # Forward
            lin = bias.copy()
            for j in range(d):
                lin += linear[j, xb[:, j], :]
            emb_batch = emb[np.arange(d), xb.T, :].transpose(1, 0, 2)  # (B, d, k)
            sum_emb = emb_batch.sum(axis=1)
            sum_sq = (emb_batch ** 2).sum(axis=1)
            fm = 0.5 * ((sum_emb ** 2 - sum_sq).sum(axis=1))
            logits = lin + fm[:, None] * fm_w[None, :]
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = (probs / bsz).astype(np.float32)
            # Gradients
            dbias = dlogits.sum(axis=0)
            dfm_w = (dlogits * fm[:, None]).sum(axis=0)
            dfm = (dlogits * fm_w[None, :]).sum(axis=1)  # (B,)
            # linear gradient
            dlinear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(dlinear[j], xb[:, j], dlogits)
            # FM embedding gradient
            demb = np.zeros_like(emb)
            # dfm/de_j = (sum_emb - e_j) * dfm[:, None]
            for j in range(d):
                e_j = emb_batch[:, j, :]  # (B, k)
                grad = (sum_emb - e_j) * dfm[:, None]
                np.add.at(demb[j], xb[:, j], grad)
            # Add L2
            dlinear += l2 * linear
            demb += l2 * emb
            dfm_w += l2 * fm_w
            dbias = dbias + l2 * bias  # bias also regularized
            grads = [dlinear, demb, dfm_w, dbias]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    # Grid search on tuning split
    base_rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for idx, cfg in enumerate(GRID):
        rng = np.random.default_rng(SEED + idx + 1)
        params = train_model(X_train, y_train, d, C, cfg["k"], cfg["lr"], cfg["l2"], TUNE_EPOCHS, rng)
        acc = accuracy(params, X_tune, y_tune, d, C, cfg["k"])
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    # Retrain on full data with best config
    rng = np.random.default_rng(SEED + 999)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(X, y, d, C, best_cfg["k"], best_cfg["lr"], best_cfg["l2"], epochs, rng)
    linear, emb, fm_w, bias = final_params
    # Write weights
    magic = 0x464D4C31  # FML1
    header = struct.pack("<4i", magic, d, best_cfg["k"], C)
    out = header
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += fm_w.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax).
 * Weights: magic 0x464D4C31, d, k, C; float32 linear[d][256][C], emb[d][256][k], fm_w[C], bias[C]. */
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
    if (C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * k
        + 4L * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256 * C;
    const float *fm_w = emb + (long)d * 256 * k;
    const float *bias = fm_w + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        // linear term
        for (int c = 0; c < C; c++) lin[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *row = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin[c] += row[c];
        }
        // FM term
        for (int u = 0; u < k; u++) { sum_emb[u] = 0.0f; sum_sq[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * k;
            for (int u = 0; u < k; u++) {
                float val = e[u];
                sum_emb[u] += val;
                sum_sq[u] += val * val;
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < k; u++) fm += 0.5f * (sum_emb[u] * sum_emb[u] - sum_sq[u]);
        // final logits
        unsigned char best = 0;
        float best_score = lin[0] + fm * fm_w[0];
        for (int c = 1; c < C; c++) {
            float score = lin[c] + fm * fm_w[c];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```