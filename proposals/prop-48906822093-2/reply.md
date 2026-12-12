```hypothesis
Family: label-fm (Factorization Machine).
Why: Adult has strong feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via K-dim latent vectors with only O(d·K) params per feature value. With d=14, K=8, adds ~1K params vs linear's ~100, but models 91 interactions. Should beat label-linear (0.8524) near label-mlp16 (0.8591) at lower inference cost (no hidden layer matmul, just 91 dot products of size K).
Failure signal: If dev accuracy ≤0.853 (no meaningful gain over linear) or Ir/item >1500 (slower than label-mlp16).
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses embedding dim K on tuning split (last 20%), then trains on all.
Exports per-column lookup tables: magic 0x464D4C31, d, K, C; float32 W[d][C][256], V[d][C][256][K]."""
import json, math, struct, sys
import numpy as np

K_CHOICES = [4, 8, 16]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
TUNE_EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    d = X.shape[1]
    enc = []
    feature_info = []
    flat_idx = np.full((d, 256), -1, dtype=np.int32)
    idx = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]
            enc.append(E)
            feature_info.append((j, True, 1))
            for v in range(256):
                flat_idx[j, v] = idx
            idx += 1
        else:
            vals = np.unique(X[:, j])
            n_vals = len(vals)
            E = np.zeros((256, n_vals), np.float32)
            E[vals, np.arange(n_vals)] = 1.0
            enc.append(E)
            feature_info.append((j, False, n_vals))
            for v in range(256):
                if E[v].any():
                    flat_idx[j, v] = idx + np.argmax(E[v])
            idx += n_vals
    return enc, feature_info, flat_idx, idx


def get_active_features(X, flat_idx):
    n, d = X.shape
    active = np.empty((n, d), dtype=np.int32)
    for j in range(d):
        active[:, j] = flat_idx[j, X[:, j]]
    return active


def train_fm(X, y, active, total_features, C, K, rng, epochs, batch_size, lr, l2):
    n = X.shape[0]
    d = active.shape[1]
    scale_W = math.sqrt(6.0 / total_features)
    scale_V = math.sqrt(6.0 / (total_features * K))
    W = (rng.uniform(-1, 1, (C, total_features)) * scale_W).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, total_features, K)) * scale_V).astype(np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx_batch = order[s:s+batch_size]
            af = active[idx_batch]
            yy = y[idx_batch]
            B = len(yy)
            scores = np.zeros((B, C), np.float32)
            v_cache = {}
            sum_v_cache = {}
            for c in range(C):
                linear = np.zeros(B, np.float32)
                for j in range(d):
                    linear += W[c, af[:, j]]
                v = V[c, af]
                sum_v = v.sum(axis=1)
                sum_v2 = np.sum(v * v, axis=(1, 2))
                inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - sum_v2)
                scores[:, c] = linear + inter
                v_cache[c] = v
                sum_v_cache[c] = sum_v
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]
                for j in range(d):
                    np.add.at(grad_W[c], af[:, j], g)
                v = v_cache[c]
                sum_v = sum_v_cache[c][:, None, :]
                grad_v = (sum_v - v) * g[:, None, None]
                for j in range(d):
                    np.add.at(grad_V[c, af[:, j]], np.arange(B)[:, None], grad_v[:, j, :])
            grad_W += l2 * W
            grad_V += l2 * V
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (V, grad_V, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, V


def evaluate_fm(X, y, active, W, V, C):
    n = X.shape[0]
    d = active.shape[1]
    scores = np.zeros((n, C), np.float32)
    for c in range(C):
        linear = np.zeros(n, np.float32)
        for j in range(d):
            linear += W[c, active[:, j]]
        v = V[c, active]
        sum_v = v.sum(axis=1)
        sum_v2 = np.sum(v * v, axis=(1, 2))
        inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - sum_v2)
        scores[:, c] = linear + inter
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)
    enc, feature_info, flat_idx, total_features = build_encoding(X, types)
    active = get_active_features(X, flat_idx)
    n = len(X)
    n_tune = n // 5
    train_idx = slice(0, n - n_tune)
    tune_idx = slice(n - n_tune, n)
    X_train, y_train = X[train_idx], y[train_idx]
    active_train = active[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    active_tune = active[tune_idx]
    best_K = K_CHOICES[0]
    best_acc = -1
    n_train = len(X_train)
    tune_epochs = min(TUNE_EPOCHS, math.ceil(SAMPLES / n_train))
    for K in K_CHOICES:
        rng_K = np.random.default_rng(SEED + K)
        W, V = train_fm(X_train, y_train, active_train, total_features, C, K,
                        rng_K, tune_epochs, BATCH, LR, L2)
        acc = evaluate_fm(X_tune, y_tune, active_tune, W, V, C)
        if acc > best_acc:
            best_acc = acc
            best_K = K
    rng_full = np.random.default_rng(SEED + best_K)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, V = train_fm(X, y, active, total_features, C, best_K,
                    rng_full, max_epochs, BATCH, LR, L2)
    col_W = []
    col_V = []
    idx = 0
    for j, (col, is_ord, nf) in enumerate(feature_info):
        W_col = np.zeros((C, 256), np.float32)
        V_col = np.zeros((C, 256, best_K), np.float32)
        if is_ord:
            for v in range(256):
                fi = flat_idx[col, v]
                W_col[:, v] = W[:, fi]
                V_col[:, v] = V[:, fi]
        else:
            E = enc[j]
            for v in range(256):
                if E[v].any():
                    fi = idx + np.argmax(E[v])
                    W_col[:, v] = W[:, fi]
                    V_col[:, v] = V[:, fi]
        col_W.append(W_col)
        col_V.append(V_col)
        if not is_ord:
            idx += nf
    out = struct.pack("<4i", 0x464D4C31, d, best_K, C)
    for j in range(d):
        out += col_W[j].astype("<f4").tobytes()
        out += col_V[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index.
 * Weights: magic 0x464D4C31, d, K, C; then per column: W[C*256], V[C*256*K] (float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)d * (C * 256 + C * 256 * K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *weights = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc