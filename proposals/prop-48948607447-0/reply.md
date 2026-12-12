```hypothesis
Family: label-fm (Factorization Machine with ReLU skip connection). 
Why: Optdigits pixels exhibit local stroke patterns (pairwise feature interactions) that linear models miss. A rank-R factorization adds O((D+R)*C) params and captures pairwise interactions via h=ReLU(V^T x), then scores = x^T W + h^T U + b. This bridges linear (0.961) and MLP (0.977) with only ~2x linear's inference cost. 
Failure mode: If rank R=8 is too low to capture stroke combos, or if overfitting on 2867 samples pushes dev below 0.965.
```
```python
"""label-fm: Factorization Machine with ReLU skip connection for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes per-byte types (ordinal z-scored, categorical one-hot). Model: scores = x^T W + b + ReLU(x^T V)^T U + c.
Tunes rank R and LR on last 20% of train, then retrains on all. Adam, L2, deterministic seed 1.
Exports: magic 0x464D31, d, R, C; float32 T_lin[d][256][C], b[C], T_v[d][256][R], U[R][C], c[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
R_GRID = [4, 8, 16]
LR_GRID = [1e-2, 3e-3]
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 50
FINAL_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # (n, C)


def evaluate(Z, y, W, b, V, U, c):
    lin = Z @ W + b
    h = np.maximum(Z @ V, 0)
    fm = h @ U + c
    logits = lin + fm
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(Ztr, ytr, Zva, yva, K, C, R, lr, epochs, rng):
    # init
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (K, R)) * math.sqrt(6.0 / K)).astype(np.float32)
    U = (rng.uniform(-1, 1, (R, C)) * math.sqrt(6.0 / R)).astype(np.float32)
    c = np.zeros(C, np.float32)
    params = [W, b, V, U, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Ztr.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            # forward
            lin = z @ W + b
            h = z @ V
            h_relu = np.maximum(h, 0)
            fm = h_relu @ U + c
            logits = lin + fm
            # backward
            dlogits = softmax_cross_entropy_grad(logits, yy)  # (b, C)
            dW = z.T @ dlogits + L2 * W
            db = dlogits.sum(0)
            dU = h_relu.T @ dlogits + L2 * U
            dc = dlogits.sum(0)
            dh_relu = dlogits @ U.T
            dh = dh_relu * (h > 0)
            dV = z.T @ dh + L2 * V
            grads = [dW, db, dV, dU, dc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b, V, U, c


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    # encoding
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    K = Z.shape[1]
    n = Z.shape[0]
    # split last 20% for tuning
    n_tune = n // 5
    idx_tr = np.arange(n - n_tune)
    idx_va = np.arange(n - n_tune, n)
    Ztr, ytr = Z[idx_tr], y[idx_tr]
    Zva, yva = Z[idx_va], y[idx_va]
    # grid search
    best_acc, best_cfg, best_params = -1, None, None
    for R in R_GRID:
        for lr in LR_GRID:
            rng = np.random.default_rng(SEED)
            W, b, V, U, c = train_model(Ztr, ytr, Zva, yva, K, C, R, lr, TUNE_EPOCHS, rng)
            acc = evaluate(Zva, yva, W, b, V, U, c)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (R, lr)
                best_params = (W, b, V, U, c)
    # retrain on all
    R, lr = best_cfg
    rng = np.random.default_rng(SEED)
    W, b, V, U, c = train_model(Z, y, Z, y, K, C, R, lr, FINAL_EPOCHS, rng)
    # build lookup tables
    T_lin = np.zeros((d, 256, C), np.float32)
    T_v = np.zeros((d, 256, R), np.float32)
    off = 0
    for j, E in enumerate(enc):
        w_j = W[off:off + E.shape[1]]
        v_j = V[off:off + E.shape[1]]
        T_lin[j] = (E.astype(np.float32) @ w_j).astype(np.float32)
        T_v[j] = (E.astype(np.float32) @ v_j).astype(np.float32)
        off += E.shape[1]
    # pack weights
    out = struct.pack("<4i", 0x464D31, d, R, C)
    out += T_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += T_v.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm: Factorization Machine with ReLU skip. ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || R < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * R + (long)R * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T_lin = (const float *)(hd + 4);
    const float *b = T_lin + (long)d * 256 * C;
    const float *T_v = b + C;
    const float *U = T_v + (long)d * 256 * R;
    const float *c = U + (long)R * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_lin = malloc(sizeof(float) * C);
    float *h = malloc(sizeof(float) * R);
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c_ = 0; c_ < C; c_++) acc_lin[c_] = b[c_];
        for (int r = 0; r < R; r++) h[r] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *tlin = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tv = T_v + ((long)j * 256 + xi[j]) * R;
            for (int c_ = 0; c_ < C; c_++) acc_lin[c_] += tlin[c_];
            for (int r = 0; r < R; r++) h[r] += tv[r];
        }
        for (int r = 0; r < R; r++) if (h[r] < 0.0f) h[r] = 0.0f;
        for (int c_ = 0; c_ < C; c_++) score[c_] = acc_lin[c_] + c[c_];
        for (int r = 0; r < R; r++) {
            float hr = h[r];
            const float *ur = U + (long)r * C;
            for (int c_ = 0; c_ < C; c_++) score[c_] += hr * ur[c_];
        }
        unsigned char best = 0;
        for (int c_ = 1; c_ < C; c_++) if (score[c_] > score[best]) best = (unsigned char)c_;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```