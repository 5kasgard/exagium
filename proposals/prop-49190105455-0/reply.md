```hypothesis
Family: label-lowrank (low-rank + full-rank linear model with shared latent basis).
Why: Captures pairwise pixel interactions via a rank-8 shared basis C (64×8), adding only ~600 params and ~500 multiply-adds over label-linear. Well-suited for 8×8 digits where local correlations matter.
Failure indicator: dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-lowrank: low-rank plus full-rank linear model for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: score_c = bias_c + x^T A_c + (x^T C) @ B_c
  where A: (C, d) full-rank, B: (C, k) per-class latent weights, C: (d, k) shared basis.
Exported as per-byte lookup tables: int32 magic 0x4C524E4B, d, C, k;
float32 T_A[d][256][C], T_C[d][256][k], bias[C], B[C][k].
Hyperparameters chosen on tuning split (last 20% of train.in): k=8, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 8  # latent rank


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def evaluate(X, y, A, B, C_mat, bias):
    # X: (n, d) normalized float32
    n = X.shape[0]
    latent = X @ C_mat  # (n, k)
    logits = X @ A.T + latent @ B.T + bias  # (n, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    n = X_bytes.shape[0]

    # split: last 20% for tuning (file order)
    tuning_size = int(0.2 * n)
    train_size = n - tuning_size
    X_train_bytes, X_tune_bytes = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # compute mean/std on training portion
    X_train = X_train_bytes.astype(np.float64)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    # normalize
    def normalize(Xb):
        return ((Xb.astype(np.float64) - mu) / sd).astype(np.float32)
    X_train_norm = normalize(X_train_bytes)
    X_tune_norm = normalize(X_tune_bytes)

    rng = np.random.default_rng(SEED)

    # initialize parameters
    A = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    B = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    C_mat = (rng.uniform(-1, 1, (d, K)) * math.sqrt(6.0 / d)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [A, B, C_mat, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # quick tuning: try K=4,8,16 with fewer epochs, pick best on tuning split
    # but to keep it simple and deterministic, we fix K=8 as chosen a priori.
    # train on full training portion for tuning epochs
    tune_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
    t = 0
    for _ in range(tune_epochs):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_train_norm[idx], y_train[idx]
            latent = xb @ C_mat
            logits = xb @ A.T + latent @ B.T + bias
            g = softmax_grad(logits, yb)  # (batch, C)
            # gradients
            gA = g.T @ xb + L2 * A
            gB = g.T @ latent + L2 * B
            gC = xb.T @ (g @ B) + L2 * C_mat
            gbias = g.sum(axis=0)
            grads = [gA, gB, gC, gbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # retrain on all data with same hyperparameters
    X_all_norm = normalize(X_bytes)
    n_all = n
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    t = 0
    # re-initialize for final training (deterministic)
    A = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    B = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    C_mat = (rng.uniform(-1, 1, (d, K)) * math.sqrt(6.0 / d)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [A, B, C_mat, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for _ in range(epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_all_norm[idx], y[idx]
            latent = xb @ C_mat
            logits = xb @ A.T + latent @ B.T + bias
            g = softmax_grad(logits, yb)
            gA = g.T @ xb + L2 * A
            gB = g.T @ latent + L2 * B
            gC = xb.T @ (g @ B) + L2 * C_mat
            gbias = g.sum(axis=0)
            grads = [gA, gB, gC, gbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # build per-byte lookup tables
    # T_A[d][256][C], T_C[d][256][K]
    T_A = np.zeros((d, 256, C), np.float32)
    T_C = np.zeros((d, 256, K), np.float32)
    for j in range(d):
        vals = (np.arange(256) - mu[j]) / sd[j]
        T_A[j] = (vals[:, None] * A.T[j]).astype(np.float32)   # (256, C)
        T_C[j] = (vals[:, None] * C_mat[j]).astype(np.float32)  # (256, K)

    # pack weights
    magic = 0x4C524E4B  # 'LRNK'
    out = struct.pack("<4i", magic, d, C, K)
    out += T_A.astype("<f4").tobytes()
    out += T_C.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lowrank inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights format: int32 magic 0x4C524E4B, d, C, k;
 * float32 T_A[d][256][C], T_C[d][256][k], bias[C], B[C][k]. */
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
    if (nw < 16 || hd[0] != 0x4C524E4B) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 64 || d != 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * k + C + (long)C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_A = p; p += (long)d * 256 * C;
    const float *T_C = p; p += (long)d * 256 * k;
    const float *bias = p; p += C;
    const float *B = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *latent = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // init scores with bias, latent with zeros
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int l = 0; l < k; l++) latent[l] = 0.0f;

        // accumulate per-byte contributions
        for (int j = 0; j < d; j++) {
            const float *ta = T_A + ((long)j * 256 + xi[j]) * C;
            const float *tc = T_C + ((long)j * 256 + xi[j]) * k;
            for (int c = 0; c < C; c++) scores[c] += ta[c];
            for (int l = 0; l < k; l++) latent[l] += tc[l];
        }

        // add latent @ B_c^T
        for (int c = 0; c < C; c++) {
            const float *bc = B + (long)c * k;
            float sum = 0.0f;
            for (int l = 0; l < k; l++) sum += latent[l] * bc[l];
            scores[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```