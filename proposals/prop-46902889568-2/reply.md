```hypothesis
Family: label-mlp-tune — a one-hidden-layer MLP with hidden size chosen on the 20% tuning split (last 20% of train.in).
Why: The adult task has non-linear feature interactions (e.g., education × occupation) that a linear model misses. A small MLP captures these; tuning the hidden size on the held-out tuning split prevents overfitting and selects the best capacity for the data. The same weight format as label-linear/label-mlp16 lets us reuse the fast, validated infer.c.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >20%, the added complexity isn't justified.
```

```python
"""label-mlp-tune: one-hidden-layer MLP with hidden size tuned on the last 20% of train.in.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports the same weight format as label-linear (magic 0x54424C31, d, H, C, T, b1, [W2, b2])."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN_GRID = [0, 8, 16, 32, 64]   # 0 = linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def preprocess(X, types, fit=True, encoders=None):
    """Return (Z, encoders). Z is float32 design matrix. encoders is list per column."""
    n, d = X.shape
    if fit:
        encoders = []
    Z_parts = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
                enc = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None].astype(np.float32)
                encoders.append(enc)
            else:
                enc = encoders[j]
            Z_parts.append(enc[v])
        else:   # categorical
            if fit:
                vals = np.unique(v)
                E = np.zeros((256, len(vals)), dtype=np.float32)
                E[vals, np.arange(len(vals))] = 1.0
                encoders.append(E)
            else:
                E = encoders[j]
            Z_parts.append(E[v])
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    return Z, encoders


def train_mlp(Z, y, H, rng, n_epochs):
    """Train MLP on full data Z (n x k), return params list."""
    n, k = Z.shape
    C = 2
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
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward + grad
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def eval_mlp(Z, y, params, H):
    n = Z.shape[0]
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    n_total = X.shape[0]
    n_tune = n_total // 5
    n_train = n_total - n_tune
    # split by file order (last 20% is tuning)
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    # preprocess on train split
    Z_train, encoders = preprocess(X_train, types, fit=True)
    Z_tune, _ = preprocess(X_tune, types, fit=False, encoders=encoders)

    rng = np.random.default_rng(SEED)
    # choose hidden size on tuning split
    best_H, best_acc = -1, -1.0
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for H in HIDDEN_GRID:
        params = train_mlp(Z_train, y_train, H, rng, n_epochs)
        acc = eval_mlp(Z_tune, y_tune, params, H)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # retrain on full data with best_H
    Z_full, encoders_full = preprocess(X, types, fit=True)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    rng_final = np.random.default_rng(SEED)  # reset seed for deterministic final train
    final_params = train_mlp(Z_full, y, best_H, rng_final, n_epochs_full)

    # export weights in the same format as label-linear
    if best_H:
        W1, b1, W2, b2 = final_params
        W = best_H
    else:
        W1, b1 = final_params
        W = C
    d = X.shape[1]
    # Build T: list of d arrays, each (256, W)
    T = []
    off = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            E = encoders_full[j]          # (256, 1)
            T.append((E @ W1[off:off+1]).astype(np.float32))
            off += 1
        else:
            E = encoders_full[j]          # (256, n_cat)
            T.append((E @ W1[off:off+E.shape[1]]).astype(np.float32))
            off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, best_H, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if best_H:
        out += final_params[2].astype("<f4").tobytes() + final_params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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