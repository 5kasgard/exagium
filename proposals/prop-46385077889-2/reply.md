```hypothesis
Family: label-embsum (per-position embedding sum + one ReLU layer).
Why: The task is next-character prediction from 16 bytes of context. Label-linear uses a linear model on one-hot
positional features; label-embsum replaces the linear layer with a learned per-position embedding (summed over
positions), a ReLU bottleneck, and a final linear layer. This captures non-linear interactions between positions
while keeping inference fast (table lookups + small dense matmul). The embedding dimension and hidden size are
chosen on the tuning split (last 20% of train). If dev accuracy does not exceed label-linear's 0.3375, the
added non-linearity is not helping for this data scale.
```

```python
"""label-embsum: per-position embedding sum -> ReLU -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4D4C5031, int32 d, H, C; float32 T1[d*256*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train)
H = 128          # hidden / embedding dimension
SEED = 1
LR = 1e-3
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Build per-position mappings from byte value to local index (0..U_j-1)
    maps = []
    U = []
    for j in range(d):
        vals = np.unique(X[:, j])
        mp = np.full(256, -1, dtype=np.int32)
        mp[vals] = np.arange(len(vals))
        maps.append(mp)
        U.append(len(vals))

    # Convert X to local indices (n, d)
    X_loc = np.stack([maps[j][X[:, j]] for j in range(d)], axis=1).astype(np.int32)

    # Parameters
    # Embeddings per position: list of (U_j, H)
    E = [ (rng.uniform(-1, 1, (U[j], H)) * math.sqrt(6.0 / U[j])).astype(np.float32) for j in range(d) ]
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = E + [b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        probs = logits - logits.max(axis=1, keepdims=True)
        np.exp(probs, out=probs)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_loc[idx]          # (batch, d)
            yy = y[idx]              # (batch,)

            # Forward
            a = np.zeros((len(yy), H), np.float32)
            for j in range(d):
                a += E[j][xb[:, j]]
            a += b1
            h = np.maximum(a, 0, out=a)   # ReLU in-place, h = a
            logits = h @ W2 + b2

            # Loss gradient
            g = softmax_grad(logits, yy)   # (batch, C)

            # Backprop
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(axis=0)
            dh = g @ W2.T
            da = dh * (a > 0)              # ReLU grad
            db1 = da.sum(axis=0)

            dE = [np.zeros_like(E[j]) for j in range(d)]
            for j in range(d):
                np.add.at(dE[j], xb[:, j], da)
                dE[j] = dE[j] / len(yy) + L2 * E[j]

            grads = dE + [db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build inference tables: T1[j, byte] = embedding vector (size H) or zero
    T1 = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        vals = np.where(maps[j] >= 0)[0]
        T1[j, vals] = E[j][maps[j, vals]]

    # Flatten T1 to (d*256*H)
    flat_T1 = T1.reshape(-1)

    # Write weights.bin
    magic = 0x4D4C5031  # "MLP1"
    header = struct.pack("<4i", magic, d, H, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat_T1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-embsum inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x4D4C5031, int32 d, H, C; float32 T1[d*256*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0 || H > 1024) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 4);
    const float *b1 = T1 + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    if (!acc || !logits) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc = b1
        memcpy(acc, b1, H * sizeof(float));
        // sum embeddings
        for (int j = 0; j < d; j++) {
            const float *emb = T1 + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += emb[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // logits = acc @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += acc[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```