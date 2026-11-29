```hypothesis
Family: label-mlptune. A logistic regression (H=0) or one-hidden-layer ReLU MLP (H>0) with per-pixel embedding tables, where hidden size H is selected from {0,4,8,16} by accuracy on the last 20% of train.in (tuning split), then retrained on all training data. This should beat label-linear (fixed H=0) because a small hidden layer can capture non-linearities in the optdigits pixels, while H=0 remains an option if linear is sufficient. If no H>0 improves tuning accuracy, it matches label-linear exactly at same cost; otherwise it gains accuracy at modest extra cost (H=8 adds ~600 multiply-adds vs 640 for linear).
```

```python
"""label-mlptune: tuned hidden size MLP with per-pixel embedding tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, stdlib + numpy.
Chooses H in {0,4,8,16} on the last 20% of train.in (tuning split), then trains on all data.
Exports same format as label-linear: magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; if H: W2[H][C], b2[C] (W = H or C)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [0, 4, 8, 16]  # hidden sizes to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and total dim."""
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


def build_design_matrix(X, enc):
    """X: (n, d) uint8, enc: list of (256, dim_j) -> Z: (n, sum dim_j) float32"""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """logits: (n, C), y: (n,) int -> gradient (n, C) float32"""
    logits = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)


def train_model(Z, y, H, C, rng):
    """Train on given data, return params (W1, b1, W2, b2) and encoding not needed here."""
    n, k = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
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
            if H:
                a = z @ params[0] + params[1]
                h = np.maximum(a, 0)
                g = softmax_grad(h @ params[2] + params[3], yy)
                gh = (g @ params[2].T) * (a > 0)
                grads = [z.T @ gh + L2 * params[0], gh.sum(0),
                         h.T @ g + L2 * params[2], g.sum(0)]
            else:
                g = softmax_grad(z @ params[0] + params[1], yy)
                grads = [z.T @ g + L2 * params[0], g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def predict(Z, params, H, C):
    """Return predicted class indices (n,) for given design matrix."""
    n = Z.shape[0]
    if H:
        a = Z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
    else:
        logits = Z @ params[0] + params[1]
    return logits.argmax(axis=1)


def evaluate(X, y, enc, H, C, rng):
    """Train on X,y and return accuracy on same set (for tuning) and params."""
    Z = build_design_matrix(X, enc)
    params = train_model(Z, y, H, C, rng)
    pred = predict(Z, params, H, C)
    return (pred == y).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n_total = len(X_all)
    n_tune = n_total // 5
    train_idx = slice(0, n_total - n_tune)
    tune_idx = slice(n_total - n_tune, n_total)

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_tune, y_tune = X_all[tune_idx], y_all[tune_idx]

    # Compute encoding on training split only (for tuning phase)
    enc_train = encode_features(X_train, types)
    Z_train = build_design_matrix(X_train, enc_train)
    Z_tune = build_design_matrix(X_tune, enc_train)

    best_H, best_acc, best_params = 0, -1.0, None
    for H in H_CANDIDATES:
        rng = np.random.default_rng(SEED + H)  # deterministic per H
        params = train_model(Z_train, y_train, H, C, rng)
        pred = predict(Z_tune, params, H, C)
        acc = (pred == y_tune).mean()
        if acc > best_acc or (acc == best_acc and H < best_H):
            best_H, best_acc, best_params = H, acc, params

    # Retrain on full data with best_H
    enc_full = encode_features(X_all, types)
    Z_full = build_design_matrix(X_all, enc_full)
    rng_full = np.random.default_rng(SEED + best_H)
    final_params = train_model(Z_full, y_all, best_H, C, rng_full)

    # Build lookup tables T for inference (same as label-linear)
    d = X_all.shape[1]
    W = best_H if best_H else C
    off, T = 0, []
    for E in enc_full:
        T.append((E.astype(np.float32) @ final_params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, best_H, C) + np.stack(T).astype("<f4").tobytes()
    out += final_params[1].astype("<f4").tobytes()  # b1
    if best_H:
        out += final_params[2].astype("<f4").tobytes()  # W2
        out += final_params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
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