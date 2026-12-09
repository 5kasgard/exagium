```hypothesis
Family: label-mlp8 (small MLP with 8 hidden units, tuned from {4,8,12,16} on 20% tuning split).
Why: Optdigits 8x8 pixels have spatial interactions (strokes, loops) that linear models miss; a tiny ReLU layer captures these at minimal cost (table-based first layer + 8×10 dense). The 8-unit width balances nonlinearity vs. overfitting on 2867 samples.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 6000, the task is near-linearly-separable or the overhead isn't justified.
```

```python
"""label-mlp8: Table family with one ReLU layer (H tuned ∈ {4,8,12,16} on last 20% of train).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Format: int32 magic 0x4D4C5038, d, H, C; float32 T[d][256][W], b1[W], W2[H][C], b2[C] (W=H)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [4, 8, 12, 16]
MAGIC = 0x4D4C5038  # 'MLP8'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_encoding(X, types):
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(X, enc):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_eval(Ztr, ytr, Zte, yte, H, C, rng):
    n, k = Ztr.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # eval
    a = Zte @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    acc = (pred == yte).mean()
    return acc, params


def build_tables(enc, params, d, H, C):
    W1, b1, W2, b2 = params
    W = H
    T = []
    off = 0
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T).astype("<f4")
    b1 = b1.astype("<f4")
    W2 = W2.astype("<f4")
    b2 = b2.astype("<f4")
    return T, b1, W2, b2


def write_weights(path, d, H, C, T, b1, W2, b2):
    W = H
    expected = 16 + 4 * (d * 256 * W + W + H * C + C)
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n_all = len(X_all)
    n_tune = n_all // 5
    n_train = n_all - n_tune
    # split: first 80% train, last 20% tune (file order)
    X_tr, X_te = X_all[:n_train], X_all[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]

    enc = make_encoding(X_tr, card["input"]["types"])
    Z_tr = encode(X_tr, enc)
    Z_te = encode(X_te, enc)

    best_H, best_acc, best_params = None, -1.0, None
    for H in H_CANDIDATES:
        rng = np.random.default_rng(SEED + H * 1000)
        acc, params = train_eval(Z_tr, y_tr, Z_te, y_te, H, C, rng)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # retrain on all data with best_H
    enc_full = make_encoding(X_all, card["input"]["types"])
    Z_all = encode(X_all, enc_full)
    rng = np.random.default_rng(SEED + best_H * 1000)
    # reuse train_eval but on full data (no eval needed)
    n, k = Z_all.shape
    W1 = (rng.uniform(-1, 1, (k, best_H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(best_H, np.float32)
    W2 = (rng.uniform(-1, 1, (best_H, C)) * math.sqrt(6.0 / best_H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y_all[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    T, b1_f, W2_f, b2_f = build_tables(enc_full, params, X_all.shape[1], best_H, C)
    write_weights(sys.argv[4], X_all.shape[1], best_H, C, T, b1_f, W2_f, b2_f)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp8 infer: ./infer weights.bin in.rec N
 * Table family with one ReLU layer (H=4,8,12,16 chosen at train time). */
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
    if (nw < 16 || hd[0] != 0x4D4C5038) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H;
    if (C < 1 || C > 256 || H < 1 || H > 256 ||
        nw != 16 + 4L * ((long)d * 256 * W + W + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```