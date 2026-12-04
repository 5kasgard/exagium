```hypothesis
We propose a new family "label-mlp-tune" that searches over hidden layer size H ∈ {0, 8, 16, 32} on the tuning split (last 20% of train) and then retrains on all data with the best H. The data is small (64 ordinal features) and likely benefits from a small non-linear layer; tuning H avoids overfitting and matches label-linear when H=0 is optimal. If the best H is 0 and dev accuracy does not exceed label-linear, or if the added search does not improve over a fixed small H, the family does not justify its complexity.
```
```python
"""label-mlp-tune: Table family with tuned hidden size H ∈ {0,8,16,32}.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses H on last 20% of train.in, then trains on all."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [0, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_ordinal(X, stats=None):
    """X: (n, d) uint8. Returns Z: (n, d) float32 and stats (mu, sd) per feature."""
    n, d = X.shape
    if stats is None:
        mu = X.mean(axis=0).astype(np.float64)
        sd = X.std(axis=0).astype(np.float64)
        sd[sd == 0] = 1.0
        stats = (mu, sd)
    else:
        mu, sd = stats
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)
    return Z, stats

def train_model(Z, y, H, rng, epochs):
    """Train on encoded data Z (n, k), labels y. Returns params list."""
    n, k = Z.shape
    C = int(y.max() + 1)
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
    def sg(S):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return (P / len(y)).astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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

def evaluate(Z, y, params, H):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        scores = h @ W2 + b2
    else:
        W1, b1 = params
        scores = Z @ W1 + b1
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def build_tables(card, X, stats, params, H):
    """Construct the per-byte lookup tables T for the final weights."""
    d = card["input"]["bytes"]
    C = card["classes"]
    W = H if H else C
    # For each feature j, encoding matrix E is (256,1) with z-scored values
    mu, sd = stats
    T_list = []
    for j in range(d):
        vals = (np.arange(256) - mu[j]) / sd[j]
        E = vals[:, None].astype(np.float32)   # (256,1)
        # slice of W1 for this feature
        w = params[0][j:j+1, :]   # (1, W)
        Tj = E @ w                # (256, W)
        T_list.append(Tj)
    T = np.stack(T_list, axis=0)  # (d, 256, W)
    return T.astype("<f4")

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    val_size = int(0.2 * n)
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    best_H, best_acc = 0, -1.0
    for H in H_CHOICES:
        rng = np.random.default_rng(SEED)
        # encoding stats on train split
        Z_train, stats = encode_ordinal(X_train)
        Z_val, _ = encode_ordinal(X_val, stats)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
        params = train_model(Z_train, y_train, H, rng, epochs)
        acc = evaluate(Z_val, y_val, params, H)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Final training on all data with best_H
    rng = np.random.default_rng(SEED)
    Z_all, stats = encode_ordinal(X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_model(Z_all, y, best_H, rng, epochs)
    T = build_tables(card, X, stats, params, best_H)
    d, C = card["input"]["bytes"], card["classes"]
    W = best_H if best_H else C
    b1 = params[1].astype("<f4")
    out = struct.pack("<4i", 0x54424C31, d, best_H, C) + T.tobytes() + b1.tobytes()
    if best_H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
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