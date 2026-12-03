```hypothesis
Family: label-mlp4. A one-hidden-layer MLP with 4 ReLU units, using the same table-lookup export as label-linear. The small hidden layer adds non-linearity while keeping inference cheaper than linear (296 vs 640 multiply-adds per item). On optdigits, pixel interactions are likely captured by a few hidden units. If dev accuracy <= 0.9613 or Ir/item >= 5058, the hypothesis fails.
```

```python
"""label-mlp4: one-hidden-layer MLP with 4 ReLU units, table-lookup export.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses LR and L2 on last 20% of train.in,
then trains on all data. Exports weights in the same format as label-linear."""
import json, math, struct, sys

import numpy as np

H = 4
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2_CANDIDATES = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, enc_params=None):
    """Return encoded matrix Z (n, k) and encoding parameters for later use."""
    n, d = X.shape
    if fit:
        enc = []
        for j, t in enumerate(types):
            v = X[:, j].astype(np.float64)
            if t == "ordinal":
                mu, sd = v.mean(), v.std() or 1.0
                enc.append((mu, sd))
            else:
                vals = np.unique(X[:, j])
                enc.append(vals)
        enc_params = enc
    else:
        enc = enc_params
    Z_parts = []
    for j, t in enumerate(types):
        param = enc[j]
        if t == "ordinal":
            mu, sd = param
            Z_parts.append(((X[:, j] - mu) / sd).reshape(-1, 1))
        else:
            vals = param
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            Z_parts.append(E[X[:, j]])
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    return Z, enc_params


def sgd_step(Z, y, params, state, LR, L2, t, H, C):
    """One minibatch step of Adam. Returns updated params, state, t."""
    if H:
        W1, b1, W2, b2 = params
        mW1, mb1, mW2, mb2 = state[0][0], state[1][0], state[2][0], state[3][0]
        vW1, vb1, vW2, vb2 = state[0][1], state[1][1], state[2][1], state[3][1]
    else:
        W1, b1 = params
        mW1, mb1 = state[0][0], state[1][0]
        vW1, vb1 = state[0][1], state[1][1]

    if H:
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        logits = Z @ W1 + b1

    # softmax cross-entropy gradient
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    g = (probs / len(y)).astype(np.float32)

    if H:
        gh = (g @ W2.T) * (a > 0)
        grads = [
            Z.T @ gh + L2 * W1,
            gh.sum(0),
            h.T @ g + L2 * W2,
            g.sum(0)
        ]
        param_list = [W1, b1, W2, b2]
        m_list = [mW1, mb1, mW2, mb2]
        v_list = [vW1, vb1, vW2, vb2]
    else:
        grads = [
            Z.T @ g + L2 * W1,
            g.sum(0)
        ]
        param_list = [W1, b1]
        m_list = [mW1, mb1]
        v_list = [vW1, vb1]

    t += 1
    for i, (p, gr) in enumerate(zip(param_list, grads)):
        m = m_list[i]
        v = v_list[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    if H:
        params = [W1, b1, W2, b2]
        state = [(mW1, vW1), (mb1, vb1), (mW2, vW2), (mb2, vb2)]
    else:
        params = [W1, b1]
        state = [(mW1, vW1), (mb1, vb1)]
    return params, state, t


def evaluate(Z, y, params, H, C):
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


def train_model(Z, y, H, C, LR, L2, epochs):
    rng = np.random.default_rng(SEED)
    k = Z.shape[1]
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            params, state, t = sgd_step(Z[idx], y[idx], params, state, LR, L2, t, H, C)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]

    # split: last 20% for tuning
    n = X.shape[0]
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # encode on train split
    Z_train, enc_params = encode_features(X_train, types, fit=True)
    Z_tune, _ = encode_features(X_tune, types, fit=False, enc_params=enc_params)

    best_acc = -1.0
    best_lr = LR_CANDIDATES[0]
    best_l2 = L2_CANDIDATES[0]

    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            params = train_model(Z_train, y_train, H, C, lr, l2, MAX_EPOCHS)
            acc = evaluate(Z_tune, y_tune, params, H, C)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2

    # retrain on full data with best hyperparameters
    Z_full, enc_params_full = encode_features(X, types, fit=True)
    final_params = train_model(Z_full, y, H, C, best_lr, best_l2, MAX_EPOCHS)

    # build lookup tables T for each feature
    off = 0
    T = []
    for j, t in enumerate(types):
        param = enc_params_full[j]
        if t == "ordinal":
            mu, sd = param
            E = ((np.arange(256) - mu) / sd).reshape(-1, 1).astype(np.float32)
        else:
            vals = param
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        k_j = E.shape[1]
        if H:
            T.append((E @ final_params[0][off:off + k_j]).astype(np.float32))
        else:
            T.append((E @ final_params[0][off:off + k_j]).astype(np.float32))
        off += k_j

    # pack weights
    magic = 0x54424C31
    d = X.shape[1]
    W = H if H else C
    out = struct.pack("<4i", magic, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    if H:
        out += final_params[1].astype("<f4").tobytes()  # b1 (H)
        out += final_params[2].astype("<f4").tobytes()  # W2 (H, C)
        out += final_params[3].astype("<f4").tobytes()  # b2 (C)
    else:
        out += final_params[1].astype("<f4").tobytes()  # b1 (C)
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