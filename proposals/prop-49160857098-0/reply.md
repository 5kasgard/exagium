```hypothesis
We propose a small MLP with one hidden ReLU layer whose width is chosen on the tuning split (last 20% of training data). The optdigits dataset has 64 ordinal pixel features and 10 classes; a tiny non-linear model can capture interactions that a linear model misses. We grid-search H in {4,8,12,16} on the tuning split, then train on all data. This should beat label-linear (0.961) and approach label-mlp16 (0.977) with similar or lower cost if H=8 or 12 is chosen. If the best H is 0 or accuracy does not improve over linear, the hypothesis fails.
```

```python
"""Tuned one-hidden-layer MLP for label tasks with fixed-size byte items.
Chooses hidden size on the tuning split (last 20% of train.in), then trains on all data.
Exports the same table format as label-linear/label-mlp16: magic 0x54424C31, d, H, C,
float32 T[d][256][W], b1[W], (if H) W2[H][C], b2[C] where W = H if H>0 else C.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [4, 8, 12, 16]  # grid search on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_encoding(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and concatenated Z (n x total_dim)."""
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
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return enc, Z


def train_model(Z_train, y_train, Z_val, y_val, H, C, rng):
    """Train on Z_train, return (val_acc, params, W1, b1, W2, b2)."""
    n, k = Z_train.shape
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
            z, yy = Z_train[idx], y_train[idx]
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
    # validation accuracy
    if H:
        a_val = Z_val @ W1 + b1
        h_val = np.maximum(a_val, 0)
        scores = h_val @ W2 + b2
    else:
        scores = Z_val @ W1 + b1
    preds = scores.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]
    split = int(0.8 * n)  # last 20% for tuning
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Build encoding on training split only
    enc_tr, Z_tr = make_encoding(X_tr, types)
    # Apply same encoding to validation
    Z_val = np.concatenate([E[X_val[:, j]] for j, E in enumerate(enc_tr)], axis=1).astype(np.float32)

    rng = np.random.default_rng(SEED)
    best_H, best_acc = 0, -1.0
    best_params = None
    for H in H_CHOICES:
        # Use a fresh RNG for each H? We'll just use the same seed sequence by creating a new RNG each time.
        # But to be deterministic and independent, we can spawn a new RNG from the main one.
        # However, the example uses a single RNG for the whole training. We'll just use a new RNG with a fixed seed per H.
        # Actually, we should use the same random initialization distribution but different seeds for each H.
        # We'll use seed = SEED + H to keep it deterministic.
        rng_h = np.random.default_rng(SEED + H)
        acc, params = train_model(Z_tr, y_tr, Z_val, y_val, H, C, rng_h)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # Retrain on all data with best_H
    enc_all, Z_all = make_encoding(X, types)
    rng_final = np.random.default_rng(SEED + best_H)
    _, final_params = train_model(Z_all, y, Z_all, y, best_H, C, rng_final)  # second call just to get params, no val needed
    # Actually train_model returns (acc, params) but we don't need acc. We'll just call it and ignore acc.
    # But train_model does validation on the same data; that's fine.
    # We'll just call it and take params.
    _, final_params = train_model(Z_all, y, Z_all, y, best_H, C, rng_final)

    # Build lookup tables T
    W1, b1 = final_params[0], final_params[1]
    W = best_H if best_H else C
    off, T_list = 0, []
    for E in enc_all:
        T_list.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list)  # shape (d, 256, W)

    # Write weights.bin
    if best_H:
        W2, b2 = final_params[2], final_params[3]
        out = (struct.pack("<4i", 0x54424C31, X.shape[1], best_H, C) +
               T.astype("<f4").tobytes() +
               b1.astype("<f4").tobytes() +
               W2.astype("<f4").tobytes() +
               b2.astype("<f4").tobytes())
    else:
        out = (struct.pack("<4i", 0x54424C31, X.shape[1], 0, C) +
               T.astype("<f4").tobytes() +
               b1.astype("<f4").tobytes())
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