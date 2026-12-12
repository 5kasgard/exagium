```hypothesis
Factorization Machine (FM) with per-byte lookup tables: learns a bias, linear weights, and low-rank factor vectors for each of the 256 possible values of each of the 14 input bytes. The FM captures pairwise feature interactions via the factor dot-product trick (0.5*(||sum v||^2 - sum ||v||^2)), giving expressive power beyond linear models while keeping inference at O(d*k*C) (d=14, k=8, C=2 ≈ 224 FLOPs/item). Hyperparameters (k, lr, L2) are tuned on the last 20% of train.in, then retrained on all data. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000, the model fails its goal.
```
```python
import json, math, struct, sys

import numpy as np

K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3]
SEED, BATCH, SAMPLES, MAX_EPOCHS = 1, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoders(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(enc, X):
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def train_fm(Z, y, K, C, k, lr, l2, epochs, batch, seed):
    n = Z.shape[0]
    rng = np.random.default_rng(seed)
    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    V = (rng.uniform(-1, 1, (K, k, C)) * math.sqrt(6.0 / (K * k))).astype(np.float32)
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    Z_sq = Z * Z
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z = Z[idx]
            z_sq = Z_sq[idx]
            yy = y[idx]
            b = len(yy)
            # forward
            lin = z @ w
            V_sq_sum = (V * V).sum(axis=1)
            zV_sq = z_sq @ V_sq_sum
            f = np.tensordot(z, V, axes=([1], [0]))
            f_sq_sum = (f * f).sum(axis=1)
            inter = 0.5 * (f_sq_sum - zV_sq)
            logits = w0 + lin + inter
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b
            # backward
            gw0 = grad_logits.sum(axis=0)
            gw = z.T @ grad_logits + l2 * w
            gV = np.zeros_like(V)
            g = grad_logits
            for u in range(k):
                f_u = z @ V[:, u, :]
                gV[:, u, :] += 0.5 * (z.T @ (f_u * g))
                gV[:, u, :] -= 0.5 * ((z_sq.T @ g) * V[:, u, :])
            gV += l2 * V
            # adam
            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w0, w, V


def evaluate(Z, y, w0, w, V, C, k):
    lin = Z @ w
    V_sq_sum = (V * V).sum(axis=1)
    z_sq = Z * Z
    zV_sq = z_sq @ V_sq_sum
    f = np.tensordot(Z, V, axes=([1], [0]))
    f_sq_sum = (f * f).sum(axis=1)
    inter = 0.5 * (f_sq_sum - zV_sq)
    logits = w0 + lin + inter
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    enc = build_encoders(card, X_train)
    K = sum(E.shape[1] for E in enc)
    Z_train = encode(enc, X_train)
    Z_val = encode(enc, X_val)
    best_acc = -1.0
    best_cfg = None
    for ki, k in enumerate(K_CHOICES):
        for li, lr in enumerate(LR_CHOICES):
            for ri, l2 in enumerate(L2_CHOICES):
                seed = SEED + ki * 100 + li * 10 + ri
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
                w0, w, V = train_fm(Z_train, y_train, K, C, k, lr, l2, epochs, BATCH, seed)
                acc = evaluate(Z_val, y_val, w0, w, V, C, k)
                print(f"Tune: k={k} lr={lr} l2={l2} acc={acc:.4f}", file=sys.stderr)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (k, lr, l2, seed)
    k, lr, l2, seed = best_cfg
    print(f"Best: k={k} lr={lr} l2={l2} val_acc={best_acc:.4f}", file=sys.stderr)
    enc_full = build_encoders(card, X)
    K_full = sum(E.shape[1] for E in enc_full)
    Z_full = encode(enc_full, X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V = train_fm(Z_full, y, K_full, C, k, lr, l2, epochs, BATCH, seed)
    linear_table = np.zeros((d, 256, C), np.float32)
    factor_table = np.zeros((d, 256, C, k), np.float32)
    offset = 0
    for j, E in enumerate(enc_full):
        Dj = E.shape[1]
        w_j = w[offset:offset + Dj]
        V_j = V[offset:offset + Dj]
        linear_table[j] = (E @ w_j).astype(np.float32)
        for u in range(k):
            factor_table[j, :, :, u] = (E @ V_j[:, u, :]).astype(np.float32)
        offset += Dj
    out = struct.pack("<5i", 0x464D4C31, d, k, C, K_full)
    out += w0.astype("<f4").tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += factor_table.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3], K = hd[4];
    if (C < 1 || C > 256 || k < 1 || k > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + 4L * C + 4L * d * 256 * C + 4L * d * 256 * C * k;
    if (nw !=