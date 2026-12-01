```hypothesis
Family: label-mlp (one-hidden-layer MLP with tuned hidden size and learning rate). 
Why: The task has 16 categorical bytes; a linear model (label-linear) ignores interactions. A ReLU layer can capture n-gram features. Hyperparameter search on the tuning split (last 20% of train) selects capacity to avoid over/under-fitting. The table-family encoding keeps inference fast (sum of 16 embeddings + small matmul).
Failure: If dev accuracy ≤ 0.3375 (label-linear) or Ir/item > 2× label-linear without accuracy gain.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
H_CHOICES = [32, 64, 128, 256]
LR_CHOICES = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED_BASE = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n_total = X.shape[0]

    # Split: last 20% for tuning
    split_idx = int(n_total * 0.8)
    X_train, X_tune = X[:split_idx], X[split_idx:]
    y_train, y_tune = y[:split_idx], y[split_idx:]

    # Build encoding on training split only
    enc_train = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_train[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc_train.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X_train[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc_train.append(E)

    def encode(X_data, enc):
        return np.concatenate([E[X_data[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    Z_train = encode(X_train, enc_train)
    Z_tune = encode(X_tune, enc_train)
    n_train, k = Z_train.shape

    best_acc = -1.0
    best_config = None
    best_params = None

    for H in H_CHOICES:
        for LR in LR_CHOICES:
            rng = np.random.default_rng(SEED_BASE + H * 100 + int(LR * 10000))
            W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
            b1 = np.zeros(H, np.float32)
            W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
            b2 = np.zeros(C, np.float32)
            params = [W1, b1, W2, b2]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
            for _ in range(epochs):
                order = rng.permutation(n_train)
                for s in range(0, n_train, BATCH):
                    idx = order[s:s + BATCH]
                    z, yy = Z_train[idx], y_train[idx]
                    a = z @ W1 + b1
                    h = np.maximum(a, 0)
                    logits = h @ W2 + b2
                    logits = logits - logits.max(axis=1, keepdims=True)
                    exp_logits = np.exp(logits)
                    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                    probs[np.arange(len(yy)), yy] -= 1.0
                    g = (probs / len(yy)).astype(np.float32)
                    gh = g @ W2.T * (a > 0)
                    grads = [
                        z.T @ gh + L2 * W1,
                        gh.sum(0),
                        h.T @ g + L2 * W2,
                        g.sum(0)
                    ]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

            # Evaluate on tuning split
            a_tune = Z_tune @ W1 + b1
            h_tune = np.maximum(a_tune, 0)
            logits_tune = h_tune @ W2 + b2
            preds = logits_tune.argmax(axis=1)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_config = (H, LR)
                best_params = (W1.copy(), b1.copy(), W2.copy(), b2.copy())

    # Retrain on full data with best config
    H, LR = best_config
    # Rebuild encoding on full data
    enc_full = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc_full.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc_full.append(E)

    Z_full = encode(X, enc_full)
    n_full, k_full = Z_full.shape

    rng = np.random.default_rng(SEED_BASE + 999)
    W1 = (rng.uniform(-1, 1, (k_full, H)) * math.sqrt(6.0 / k_full)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build table-family weights: T[d][256][H], b1[H], W2[H][C], b2[C]
    off = 0
    T_list = []
    for E in enc_full:
        num_vals = E.shape[1]
        T_j = (E.astype(np.float32) @ W1[off:off + num_vals, :]).astype(np.float32)
        T_list.append(T_j)
        off += num_vals
    T_stack = np.stack(T_list)  # (d, 256, H)

    magic = 0x54424C31
    d = X.shape[1]
    out = struct.pack("<4i", magic, d, H, C)
    out += T_stack.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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