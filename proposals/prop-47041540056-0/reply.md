```hypothesis
Family: label-baglin (bagged linear models). Ensembles 5-11 linear models trained on bootstrap samples; each model uses the same ordinal z-scoring + Adam training as label-linear. Bagging reduces variance of the high-capacity linear model on this small dataset (2867 train, 64 features). Expect dev accuracy >0.965 (beating label-linear's 0.9613) at ~5x inference cost (~25k Ir/item), still well below label-gbdt (41k). If accuracy <=0.9613, high bias dominates and bagging cannot help.
```
```python
"""Bagged linear models for label tasks: train.py
python3 -s -P train.py card.json train.in train.key weights.bin
Trains an ensemble of linear models (label-linear) on bootstrap samples.
Chooses ensemble size on tuning split (last 20%), then retrains on all data.
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAX_MODELS = 11  # max ensemble size to try

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoders(X, types):
    """Return list of encoder matrices E_j (256, V_j) and total dim k."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def train_linear_model(X, y, C, types, seed):
    """Train a single linear model on (X,y). Returns T (d,256,C), b1 (C,)."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    enc = build_encoders(X, types)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    k = Z.shape[1]
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    T = np.zeros((d, 256, C), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        vj = E.shape[1]
        T[j] = (E @ W1[off:off+vj, :]).astype(np.float32)
        off += vj
    return T, b1.astype(np.float32)

def evaluate_ensemble(models, X, y):
    """models: list of (T, b1). Returns accuracy."""
    n, d = X.shape
    C = models[0][1].shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    for T, b1 in models:
        for j in range(d):
            scores += T[j, X[:, j], :]
        scores += b1
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    n = len(X)
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    n_train = len(X_train)
    master_rng = np.random.default_rng(SEED)
    boot_indices = [master_rng.integers(0, n_train, n_train) for _ in range(MAX_MODELS)]
    models = []
    for m in range(MAX_MODELS):
        idx = boot_indices[m]
        X_boot, y_boot = X_train[idx], y_train[idx]
        model_seed = 10000 + m
        T, b1 = train_linear_model(X_boot, y_boot, C, types, model_seed)
        models.append((T, b1))
        sys.stderr.write(f"Trained model {m+1}/{MAX_MODELS}\n")
    best_k, best_acc = 1, 0.0
    for k in range(1, MAX_MODELS + 1):
        acc = evaluate_ensemble(models[:k], X_tune, y_tune)
        sys.stderr.write(f"Ensemble size {k}: acc={acc:.4f}\n")
        if acc > best_acc:
            best_acc, best_k = acc, k
    sys.stderr.write(f"Best ensemble size: {best_k} (acc={best_acc:.4f})\n")
    final_models = []
    for m in range(best_k):
        idx = master_rng.integers(0, n, n)
        X_boot, y_boot = X[idx], y[idx]
        model_seed = 20000 + m
        T, b1 = train_linear_model(X_boot, y_boot, C, types, model_seed)
        final_models.append((T, b1))
    H = 0
    magic = 0x4C474142  # "BAGL"
    out = struct.pack("<5i", magic, best_k, d, H, C)
    for T, b1 in final_models:
        out += T.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Bagged linear models for label tasks: ./infer weights.bin in.rec N
 * Each model is a linear label-linear model (H=0). Ensemble averages logits.
 * Weights format: uint32 magic=0x4C474142 ("BAGL"), n_models, d, H=0, C;
 * then per model: float T[d][256][C], float b1[C]. */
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
    if (nw < 20 || hd[0] != 0x4C474142) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_models = hd[1];
    int d = hd[2], H = hd[3], C = hd[4];
    if (H != 0 || C < 1 || C > 256 || n_models < 1 || n_models > 100) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long per_model = 4L * d * 256 * C + 4L * C;
    if (nw != 20 + n_models * per_model) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 20 + n