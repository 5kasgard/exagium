```hypothesis
Family: label-linear-cross (linear model with hashed feature crosses).
Why: The adult dataset has known feature interactions (e.g., education × occupation) that a linear model misses. Adding all 91 pairwise crosses via a fast hash embedding captures these with minimal parameters (bucket_size × 2 per cross). Inference stays cheap: one integer hash and two float adds per cross.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the crosses do not pay off.
```

```python
"""label-linear-cross: linear model with hashed pairwise feature crosses.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Tunes bucket_size on last 20% of train.in, then trains on all data.
Weights format: magic(0x584C4E31), d, H=0, C, num_crosses, bucket_size;
               T[d][256][C] (float32), b[C], cross_emb[num_crosses][bucket_size][C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
TUNE_EPOCHS = 10
BUCKET_SIZES = [500, 1000, 2000]  # tuned on the tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_crosses(d):
    """Return list of (i,j) for all pairs i<j in lexicographic order."""
    crosses = []
    for i in range(d):
        for j in range(i + 1, d):
            crosses.append((i, j))
    return crosses


def build_encoding(X, types):
    """Return (encoders, Z_matrix, total_dim).
    encoders: list per feature: for ordinal -> (mu, sd), for categorical -> (vals, val_to_idx).
    Z_matrix: (n, total_dim) float32, one-hot for categorical, normalized for ordinal.
    """
    n, d = X.shape
    encoders = []
    cols = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            encoders.append(("ord", mu, sd))
            cols.append(((v - mu) / sd).astype(np.float32)[:, None])
        else:
            vals = np.unique(v)
            val_to_idx = {int(val): idx for idx, val in enumerate(vals)}
            encoders.append(("cat", vals, val_to_idx))
            onehot = np.zeros((n, len(vals)), np.float32)
            onehot[np.arange(n), [val_to_idx[int(x)] for x in v]] = 1.0
            cols.append(onehot)
    Z = np.concatenate(cols, axis=1)
    return encoders, Z, Z.shape[1]


def expand_main_emb(encoders, W1, C):
    """Convert compact W1 (total_dim, C) into T[d][256][C] for inference."""
    d = len(encoders)
    T = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, enc in enumerate(encoders):
        if enc[0] == "ord":
            _, mu, sd = enc
            w = W1[off:off + 1]  # (1, C)
            T[j] = (((np.arange(256) - mu) / sd)[:, None] @ w).astype(np.float32)
            off += 1
        else:
            _, vals, _ = enc
            w = W1[off:off + len(vals)]  # (num_vals, C)
            T[j][vals.astype(int)] = w
            off += len(vals)
    return T


def train_model(X, y, types, C, bucket_size, epochs, rng_seed, crosses):
    """Train on (X,y) for given epochs, return (T, b, cross_emb)."""
    n, d = X.shape
    encoders, Z, k = build_encoding(X, types)
    num_crosses = len(crosses)
    rng = np.random.default_rng(rng_seed)
    # compact params
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    cross_emb = (rng.uniform(-1, 1, (num_crosses, bucket_size, C)) *
                 math.sqrt(6.0 / bucket_size)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W1, cross_emb, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch = Z[idx]
            yy = y[idx]
            # cross indices for this batch
            cross_idx = []
            for (i, j) in crosses:
                h = (X[idx, i].astype(np.uint16) * 257 + X[idx, j].astype(np.uint16)) % bucket_size
                cross_idx.append(h)
            # forward
            logits = z_batch @ W1 + b
            for k_idx, h in enumerate(cross_idx):
                logits += cross_emb[k_idx, h]
            g = softmax_grad(logits, yy)
            # gradients
            grad_W1 = z_batch.T @ g + L2 * W1
            grad_cross = np.zeros_like(cross_emb)
            for k_idx, h in enumerate(cross_idx):
                np.add.at(grad_cross[k_idx], h, g)
            grad_cross += L2 * cross_emb
            grad_b = g.sum(axis=0)
            grads = [grad_W1, grad_cross, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    T = expand_main_emb(encoders, W1, C)
    return T, b, cross_emb


def accuracy(X, y, types, C, bucket_size, T, b, cross_emb, crosses):
    """Compute accuracy on (X,y) using the expanded weights."""
    n, d = X.shape
    correct = 0
    for i in range(n):
        logits = b.copy()
        for j in range(d):
            logits += T[j, X[i, j]]
        for k, (i1, i2) in enumerate(crosses):
            h = (X[i, i1] * 257 + X[i, i2]) % bucket_size
            logits += cross_emb[k, h]
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    crosses = make_crosses(d)
    n = X.shape[0]
    tune_size = n // 5
    train_tune_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_tune_y, tune_y = y[:-tune_size], y[-tune_size:]

    # Tune bucket_size
    best_acc, best_bucket = -1, BUCKET_SIZES[0]
    for bucket in BUCKET_SIZES:
        T, b, cross_emb = train_model(train_tune_X, train_tune_y, types, C, bucket,
                                      TUNE_EPOCHS, SEED + bucket, crosses)
        acc = accuracy(tune_X, tune_y, types, C, bucket, T, b, cross_emb, crosses)
        if acc > best_acc:
            best_acc, best_bucket = acc, bucket

    # Final training on all data
    T, b, cross_emb = train_model(X, y, types, C, best_bucket,
                                  MAX_EPOCHS, SEED, crosses)

    # Write weights
    num_crosses = len(crosses)
    out = struct.pack("<6i", 0x584C4E31, d, 0, C, num_crosses, best_bucket)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += cross_emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-linear-cross inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x584C4E31, d, H=0, C, num_crosses, bucket_size
 *   float32 T[d][256][C]
 *   float32 b[C]
 *   float32 cross_emb[num_crosses][bucket_size][C] */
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
    if (nw < 24 || hd[0] != 0x584C4E31 || hd[2] != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[3], num_crosses = hd[4], bucket_size = hd[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 24L
        + 4L * d * 256 * C
        + 4L * C
        + 4L * num_crosses * bucket_size * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 6);
    const float *b = T + (long)d * 256 * C;
    const float *cross_emb = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    int *cross_list = malloc(num_crosses * 2 * sizeof(int));
    int idx = 0;
    for (int i = 0; i < d; i++)
        for (int j = i + 1; j < d; j++) {
            cross_list[idx++] = i;
            cross_list[idx++] = j;
        }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(logits, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += t[c];
        }
        for (int c = 0; c < num_crosses; c++) {
            int i1 = cross_list[2*c], i2 = cross_list[2*c+1];
            int h = (xi[i1] * 257 + xi[i2]) % bucket_size;
            const float *ce = cross_emb + ((long)c * bucket_size + h) * C;
            for (int c2 = 0; c2 < C; c2++) logits[c2] += ce[c2];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```