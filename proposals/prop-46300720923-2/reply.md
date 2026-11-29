```hypothesis
Family: label-mlp-tune (one-hidden-layer MLP with tuned hidden size and learning rate).
Why: The task is next-character prediction from 16 bytes; a linear model on one-hot contexts cannot capture interactions between positions. A small MLP (32-128 hidden units) adds nonlinear feature combinations at modest inference cost (d*256*H + H*C ops). Hyperparameters chosen on the tuning split (last 20% of train) should yield higher accuracy than label-linear.
Failure mode: If the best tuning accuracy does not exceed label-linear's 0.3375, or if the chosen model overfits and dev accuracy drops below linear.
```

```python
import json, math, struct, sys
import numpy as np

# Constants from label-linear
SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
H_GRID = [32, 64, 128]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_encoding(X, types):
    """Return list of encoding matrices E_j (256 x n_vals) for each column."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
    return enc

def encode(X, enc):
    """X (n, d) -> Z (n, k) concatenated one-hot/ordinal."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

def train_mlp(Z, y, H, C, lr, epochs, batch, l2, seed):
    """Train MLP on Z (n, k), return params: W1, b1, W2, b2 (if H>0)."""
    n, k = Z.shape
    rng = np.random.default_rng(seed)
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
            def softmax_grad(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + l2 * W1, gh.sum(0), h.T @ g + l2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1)
                grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def predict(Z, params, H, C):
    """Return predicted class indices for Z."""
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    return np.argmax(logits, axis=1).astype(np.int64)

def save_weights(enc, params, H, C, d, out_path):
    """Write weights.bin in the label-linear format."""
    if H:
        W1, b1, W2, b2 = params
    else:
        W1, b1 = params
    W = H if H else C
    T_list = []
    off = 0
    for E in enc:
        n_vals = E.shape[1]
        Tj = (E @ W1[off:off + n_vals]).astype(np.float32)
        T_list.append(Tj)
        off += n_vals
    T_stack = np.stack(T_list)
    magic = 0x54424C31
    header = struct.pack("<4i", magic, d, H, C)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(T_stack.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        if H:
            f.write(W2.astype("<f4").tobytes())
            f.write(b2.astype("<f4").tobytes())

def main():
    card_path, train_in, train_key, out_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    card = json.load(open(card_path))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    
    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = X.shape[0]
    n_tune = n // 5
    idx = np.arange(n)
    tune_idx = idx[-n_tune:]
    train_idx = idx[:-n_tune]
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    
    best_acc = -1.0
    best_H = None
    best_lr = None
    best_enc = None
    best_params = None
    
    for H in H_GRID:
        for lr in LR_GRID:
            enc = make_encoding(X_train, types)
            Z_train = encode(X_train, enc)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
            params = train_mlp(Z_train, y_train, H, C, lr, epochs, BATCH, L2, seed=SEED)
            Z_tune = encode(X_tune, enc)
            preds = predict(Z_tune, params, H, C)
            acc = (preds == y_tune).mean()
            print(f"H={H}, lr={lr}, tune_acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lr = lr
                best_enc = enc
                best_params = params
    
    print(f"Best: H={best_H}, lr={best_lr}, tune_acc={best_acc:.4f}", file=sys.stderr)
    
    enc_full = make_encoding(X, types)
    Z_full = encode(X, enc_full)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_mlp(Z_full, y, best_H, C, best_lr, epochs_full, BATCH, L2, seed=SEED)
    save_weights(enc_full, final_params, best_H, C, d, out_path)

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