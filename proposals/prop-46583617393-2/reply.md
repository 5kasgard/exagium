```hypothesis
Family: label-mlp (one-hidden-layer MLP on per-position byte embeddings, hidden size tuned from {64,128,256} via grid search on the tuning split). The linear model (33.75%) cannot capture non-linear interactions between context positions; a hidden layer adds capacity while staying fast (O(d*H + H*C) inference). If dev accuracy ≤ 0.3375 or inference cost exceeds label-linear by >2×, the hypothesis fails.
```

```python
"""label-mlp: MLP with one hidden layer (size tuned) on per-position byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, uses only stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format compatible with label-linear infer.c (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split search
H_CHOICES = [64, 128, 256, 0]  # 0 = linear baseline
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4]
SEARCH_EPOCHS = 50
FINAL_EPOCHS = 100
BATCH = 64
SEED = 1  # final training seed


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_enc(X_sub, types):
    """Build per-position encoding matrices from a subset of data."""
    enc = []
    for j, t in enumerate(types):
        v = X_sub[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(X_sub, enc):
    """Encode records using pre-built encoding matrices."""
    return np.concatenate([E[X_sub[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def softmax_grad(logits, yy):
    """Gradient of cross-entropy with softmax: (P - one_hot) / batch."""
    logits = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(yy)), yy] -= 1.0
    return (P / len(yy)).astype(np.float32)


def train_loop(Z, y, H, C, lr, l2, epochs, batch, rng_seed):
    """Train on given encoded data, return parameters."""
    n, k = Z.shape
    rng = np.random.default_rng(rng_seed)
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
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + l2 * W1, gh.sum(0), h.T @ g + l2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return params


def eval_acc(Z, y, params, H, C):
    """Evaluate accuracy on encoded data."""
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
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]

    # Split: last 20% for tuning
    val_size = n // 5
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    # Build encoding on training split only (for hyperparameter search)
    enc_train = build_enc(train_X, types)
    Z_train = encode(train_X, enc_train)
    Z_val = encode(val_X, enc_train)

    # Grid search
    best_acc = -1.0
    best_params = None
    best_H = 0
    best_lr = 0
    best_l2 = 0
    trial = 0
    for H in H_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                trial += 1
                params = train_loop(Z_train, train_y, H, C, lr, l2, SEARCH_EPOCHS, BATCH, 100 + trial)
                acc = eval_acc(Z_val, val_y, params, H, C)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_H = H
                    best_lr = lr
                    best_l2 = l2

    # Retrain on full data with best hyperparameters
    enc_full = build_enc(X, types)
    Z_full = encode(X, enc_full)
    final_params = train_loop(Z_full, y, best_H, C, best_lr, best_l2, FINAL_EPOCHS, BATCH, SEED)

    # Prepare weights in label-linear format (magic 0x54424C31)
    d = X.shape[1]
    W = best_H if best_H else C
    # Compute per-position lookup tables T_j = E_j @ W1_slice
    off, T_list = 0, []
    for E in enc_full:
        slice_W1 = final_params[0][off:off + E.shape[1]]
        T_list.append((E @ slice_W1).astype(np.float32))
        off += E.shape[1]
    T_stacked = np.stack(T_list)  # (d, 256, W)

    b1 = final_params[1].astype(np.float32)
    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T_stacked.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if best_H:
        W2 = final_params[2].astype(np.float32)
        b2 = final_params[3].astype(np.float32)
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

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