```hypothesis
Family: label-mlp-tuned – a one-hidden-layer ReLU MLP with hidden size and learning rate chosen on the tuning split (last 20% of train.in). The optdigits pixels are ordinal and likely benefit from nonlinear feature combinations; a small MLP can capture this while staying fast. If the tuning split selects a hidden size that overfits or offers no gain over linear, accuracy will not exceed label-linear (0.9613).
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
L2 = 1e-4
HIDDEN_SIZES = [8, 16, 32, 64]
LEARNING_RATES = [1e-3, 3e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_ordinal(X, types):
    """Return list of encoding matrices (256 x dim) and total dim."""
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

def apply_encoding(X, enc):
    """X (n, d) -> Z (n, total_dim) using precomputed enc."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

def train_model(Z, y, H, C, lr, rng, epochs):
    n, k = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_params = None
    best_acc = -1.0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # evaluate on tuning set after each epoch (Z_tune, y_tune passed via closure)
        # We'll handle evaluation outside.
    return params

def predict(Z, params, H, C):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        scores = h @ W2 + b2
    else:
        W1, b1 = params
        scores = Z @ W1 + b1
    return np.argmax(scores, axis=1)

def pack_weights(card, enc, params, H, C):
    d = card["input"]["bytes"]
    W = H if H else C
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, H, C) + np.stack(T).astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4>").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]

    # Encode on train split for hyperparameter search
    enc_train = encode_ordinal(X[train_idx], card["input"]["types"])
    Z_train = apply_encoding(X[train_idx], enc_train)
    Z_tune = apply_encoding(X[tune_idx], enc_train)
    y_train, y_tune = y[train_idx], y[tune_idx]

    best_hyper = None
    best_tune_acc = -1.0
    best_epoch = 0
    best_params = None

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))

    for H in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            rng = np.random.default_rng(SEED)
            # train for full epochs, but track best on tune
            n_train, k = Z_train.shape
            if H:
                W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
                b1 = np.zeros(H, np.float32)
                W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
                b2 = np.zeros(C, np.float32)
                params = [W1, b1, W2, b2]
            else:
                W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
                params = [W1, b1]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            local_best_acc = -1.0
            local_best_params = None
            local_best_epoch = 0
            for epoch in range(epochs):
                order = rng.permutation(n_train)
                for s in range(0, n_train, BATCH):
                    idx_b = order[s:s + BATCH]
                    z, yy = Z_train[idx_b], y_train[idx_b]
                    def sg(S):
                        S = S - S.max(axis=1, keepdims=True)
                        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                        P[np.arange(len(yy)), yy] -= 1.0
                        return (P / len(yy)).astype(np.float32)
                    if H:
                        a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                        gh = (g @ W2.T) * (a > 0)
                        grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
                    else:
                        g = sg(z @ W1 + b1)
                        grads = [z.T @ g + L2 * W1, g.sum(0)]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                        p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                # evaluate on tune
                pred = predict(Z_tune, params, H, C)
                acc = (pred == y_tune).mean()
                if acc > local_best_acc:
                    local_best_acc = acc
                    local_best_params = [p.copy() for p in params]
                    local_best_epoch = epoch + 1
            if local_best_acc > best_tune_acc:
                best_tune_acc = local_best_acc
                best_hyper = (H, lr)
                best_epoch = local_best_epoch
                best_params = local_best_params
                print(f"New best: H={H}, lr={lr}, tune_acc={local_best_acc:.4f}, epoch={local_best_epoch}")

    print(f"Selected: H={best_hyper[0]}, lr={best_hyper[1]}, tune_acc={best_tune_acc:.4f}, epochs={best_epoch}")

    # Retrain on full data with best hyperparameters
    H_final, lr_final = best_hyper
    enc_full = encode_ordinal(X, card["input"]["types"])
    Z_full = apply_encoding(X, enc_full)
    rng = np.random.default_rng(SEED)
    n_full, k = Z_full.shape
    if H_final:
        W1 = (rng.uniform(-1, 1, (k, H_final)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H_final, np.float32)
        W2 = (rng.uniform(-1, 1, (H_final, C)) * math.sqrt(6.0 / H_final)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx_b = order[s:s + BATCH]
            z, yy = Z_full[idx_b], y[idx_b]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H_final:
                a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= lr_final * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    weights = pack_weights(card, enc_full, params, H_final, C)
    open(sys.argv[4], "wb").write(weights)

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