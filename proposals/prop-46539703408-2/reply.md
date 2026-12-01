```hypothesis
We propose a tuned single-hidden-layer MLP (table family) that selects hidden size H ∈ {0,16,32,64,128} and learning rate on the tuning split. The task exhibits non-linear character interactions that a linear model (H=0) cannot capture, as evidenced by GBDT's higher accuracy (0.392). A properly tuned MLP can approach this while keeping inference cost low (only ~1.5× linear for H=64). If the best configuration on dev reverts to H=0 or fails to exceed label-linear's 0.3375 accuracy, the hypothesis is falsified.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED_BASE = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Grid for tuning
H_VALUES = [0, 16, 32, 64, 128]
LR_VALUES = [1e-3, 3e-3, 1e-2]

MAGIC = 0x54424C33  # "TBL3"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_data(X, card):
    """Return list of encoding matrices (256 x dim_j) and concatenated design matrix Z."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return enc, Z


def init_params(k, H, C, rng):
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        return [W1, b1]


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def forward(Z, params, H):
    """Return logits (n x C)."""
    if H:
        a = Z @ params[0] + params[1]
        h = np.maximum(a, 0)
        return h @ params[2] + params[3]
    else:
        return Z @ params[0] + params[1]


def backward(Z, y, params, H):
    """Return gradients for params."""
    if H:
        a = Z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
        g = softmax_grad(logits, y)
        gh = (g @ params[2].T) * (a > 0)
        grad_W1 = Z.T @ gh + L2 * params[0]
        grad_b1 = gh.sum(0)
        grad_W2 = h.T @ g + L2 * params[2]
        grad_b2 = g.sum(0)
        return [grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        logits = Z @ params[0] + params[1]
        g = softmax_grad(logits, y)
        grad_W1 = Z.T @ g + L2 * params[0]
        grad_b1 = g.sum(0)
        return [grad_W1, grad_b1]


def adam_update(params, grads, state, t, lr):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9
        m += 0.1 * gr
        v *= 0.999
        v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(Z, y, params, H):
    logits = forward(Z, params, H)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(Z_train, y_train, Z_val, y_val, H, LR, seed):
    n, k = Z_train.shape
    C = int(y_train.max()) + 1
    rng = np.random.default_rng(seed)
    params = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            grads = backward(z, yy, params, H)
            t += 1
            adam_update(params, grads, state, t, LR)

    val_acc = accuracy(Z_val, y_val, params, H)
    return params, val_acc


def pack_weights(enc, params, H, d, C):
    """Pack weights into bytes following the table family format."""
    W = H if H else C
    # Compute T tables: for each position j, T[j] = E_j @ W1[offset:offset+dim_j]
    T_list = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T_list.append((E @ params[0][off:off + dim]).astype(np.float32))
        off += dim
    T_arr = np.stack(T_list)  # shape (d, 256, W)
    b1 = params[1].astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T_arr.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2 = params[2].astype("<f4").tobytes()
        b2 = params[3].astype("<f4").tobytes()
        out += W2 + b2
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Encode using all training data (to match label-linear behavior)
    enc, Z = encode_data(X, card)
    n = Z.shape[0]

    # Split: last 20% for tuning
    tune_size = n // 5
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)
    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_config = None
    best_params = None
    trial = 0

    for H in H_VALUES:
        for LR in LR_VALUES:
            seed = SEED_BASE + trial
            trial += 1
            params, val_acc = train_model(Z_train, y_train, Z_tune, y_tune, H, LR, seed)
            if val_acc > best_acc or (val_acc == best_acc and H < best_config[0]):
                best_acc = val_acc
                best_config = (H, LR)
                best_params = params
            print(f"H={H} LR={LR} val_acc={val_acc:.4f}", file=sys.stderr)

    H_best, LR_best = best_config
    print(f"Best: H={H_best} LR={LR_best} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    final_seed = SEED_BASE + 1000
    final_params, _ = train_model(Z, y, Z, y, H_best, LR_best, final_seed)

    # Write weights
    weights_bytes = pack_weights(enc, final_params, H_best, d, C)
    open(sys.argv[4], "wb").write(weights_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Tuned table family (linear or one ReLU layer) for label tasks:
 * ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x54424C33) { fprintf(stderr, "bad weights\n"); return 3; }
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