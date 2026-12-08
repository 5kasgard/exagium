```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units, hidden size tuned on validation split).
Why: The optdigits data is small (2867 train, 64 ordinal features) and label-mlp16 (16 units) already reaches 0.9770 accuracy. A slightly larger hidden layer (32) should capture more nonlinearity without overfitting, beating label-linear (0.9613) and approaching label-gbdt (0.9791) at similar inference cost (~2x label-linear). The table-based inference keeps CPU cost low.
Failure indication: If dev accuracy <= 0.9613 or inference cost > 20000 Ir/item, the model does not improve cost-accuracy tradeoff.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_H = [8, 16, 32, 64, 128]  # hidden sizes to try

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and input dimension d_enc."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # Column vector (256, 1)
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            enc.append(E)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def encode_data(X, enc):
    """Encode X (n x d) using enc list, return Z (n x k) float32."""
    parts = []
    for j, E in enumerate(enc):
        parts.append(E[X[:, j]])
    return np.concatenate(parts, axis=1).astype(np.float32)

def train_mlp(X, y, H, seed):
    """Train MLP on given data, return (T, b1, W2, b2) where T is (d, 256, W) float32, W=H."""
    n, d = X.shape
    C = 10  # from card
    rng = np.random.default_rng(seed)
    # Build encoding on this X
    types = ["ordinal"] * d  # all ordinal for optdigits
    enc = build_encoding(X, types)
    Z = encode_data(X, enc)  # (n, k)
    k = Z.shape[1]
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # After training, compute lookup tables T
    W1_final, b1_final, W2_final, b2_final = params
    off = 0
    T = []
    for E in enc:
        # E is (256, dim_j), W1_final slice is (dim_j, H)
        T.append((E @ W1_final[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T)  # (d, 256, H)
    return T, b1_final, W2_final, b2_final

def evaluate(X, y, T, b1, W2, b2, H):
    """Compute accuracy on X, y using lookup tables."""
    n, d = X.shape
    C = 10
    correct = 0
    for i in range(n):
        xi = X[i]
        acc = b1.copy()
        for j in range(d):
            acc += T[j, xi[j]]
        # ReLU
        h = np.maximum(acc, 0)
        logits = h @ W2 + b2
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    d = card["input"]["bytes"]
    C = card["classes"]
    # Validation split: last 20%
    n_val = n // 5
    idx_train = np.arange(n - n_val)
    idx_val = np.arange(n - n_val, n)
    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    best_H = None
    best_acc = -1.0
    best_model = None

    for H in CANDIDATE_H:
        print(f"Trying H={H}...", file=sys.stderr)
        T, b1, W2, b2 = train_mlp(X_train, y_train, H, SEED)
        acc = evaluate(X_val, y_val, T, b1, W2, b2, H)
        print(f"  val acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_model = (T, b1, W2, b2)

    print(f"Best H={best_H} with val acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    T_full, b1_full, W2_full, b2_full = train_mlp(X, y, best_H, SEED)
    # Save weights
    # Format: magic, d, H, C; then T (d*256*H floats), b1 (H), W2 (H*C), b2 (C)
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T_full.astype("<f4").tobytes()
    out += b1_full.astype("<f4").tobytes()
    out += W2_full.astype("<f4").tobytes()
    out += b2_full.astype("<f4").tobytes()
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