```hypothesis
Family: label-mlp1h – a one-hidden-layer MLP with hidden size tuned on the last 20% of train.in.
Why: Optdigits pixels interact non-linearly; a hidden layer captures this better than linear models.
Tuning H in {16,32,64,128} on the validation split picks the best capacity.
Failure: If dev accuracy ≤ 0.9613 (label-linear), the task is essentially linear and the hidden layer adds no value.
```

```python
import json, math, struct, sys

import numpy as np

# Tuning candidates for hidden layer size
H_CANDIDATES = [16, 32, 64, 128]
# Training hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
TUNE_SEED_BASE = 100  # base seed for tuning runs


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) for each feature."""
    enc = []
    for j, t in enumerate(types):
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


def encode_data(X, enc):
    """Apply encoding to raw byte data X (n x d) -> Z (n x k)."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def init_params(k, H, C, rng):
    """Initialize weights for MLP with one hidden layer of size H."""
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return W1, b1, W2, b2


def sgd_step(Z, y, params, state, lr, l2, t):
    """One Adam step on minibatch Z, y. Returns updated params, state, t."""
    W1, b1, W2, b2 = params
    m_list, v_list = zip(*state)
    m_list, v_list = list(m_list), list(v_list)

    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    g = (probs / len(y)).astype(np.float32)

    gh = (g @ W2.T) * (a > 0)

    grads = [
        Z.T @ gh + l2 * W1,
        gh.sum(0),
        h.T @ g + l2 * W2,
        g.sum(0)
    ]

    t += 1
    new_params = []
    new_state = []
    for i, (p, gr) in enumerate(zip(params, grads)):
        m = m_list[i] * 0.9 + 0.1 * gr
        v = v_list[i] * 0.999 + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state, t


def evaluate(Z, y, params):
    """Return accuracy on Z, y."""
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def train_mlp(X, y, types, H, seed, epochs, batch, lr, l2):
    """Train MLP on given data, return encoding and final params."""
    rng = np.random.default_rng(seed)
    enc = build_encoding(X, types)
    Z = encode_data(X, enc)
    n, k = Z.shape
    C = int(y.max()) + 1
    params = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            params, state, t = sgd_step(Z[idx], y[idx], params, state, lr, l2, t)
    return enc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Compute epochs for training splits
    def compute_epochs(n_samples):
        return min(MAX_EPOCHS, math.ceil(SAMPLES / n_samples))

    best_acc = -1.0
    best_H = None
    best_enc = None
    best_params = None

    for H in H_CANDIDATES:
        epochs = compute_epochs(len(X_train))
        enc, params = train_mlp(X_train, y_train, types, H, TUNE_SEED_BASE + H, epochs, BATCH, LR, L2)
        # Evaluate on tuning split
        Z_tune = encode_data(X_tune, enc)
        acc = evaluate(Z_tune, y_tune, params)
        print(f"H={H}, tune_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_enc = enc
            best_params = params

    print(f"Best H={best_H} with acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best_H
    final_epochs = compute_epochs(n)
    final_enc, final_params = train_mlp(X, y, types, best_H, SEED, final_epochs, BATCH, LR, L2)
    W1, b1, W2, b2 = final_params

    # Build lookup tables T for inference (same format as label-linear)
    off = 0
    T = []
    for E in final_enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]

    # Pack weights.bin
    out = struct.pack("<4i", 0x54424C31, X.shape[1], best_H, C)
    out += np.stack(T).astype("<f4").tobytes()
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