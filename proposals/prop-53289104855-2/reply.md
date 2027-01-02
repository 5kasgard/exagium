```hypothesis
Family: label-mlp2s (two-hidden-layer MLP with per-feature embedding tables, 32 and 16 units).
Why: Optdigits has 64 ordinal features; a shallow MLP with two small ReLU layers adds expressive power over label-mlp16 (1 layer, 16 units) while keeping inference fast via the same precomputed embedding tables. The first layer expands to 32 units, the second compresses to 16, then 10-class output.
Failure signal: Dev accuracy ≤ 0.9791 (label-gbdt) or instructions/item ≥ 41743.
```

```python
"""label-mlp2s: two-hidden-layer MLP (H1=32, H2=16) with per-feature embedding tables.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Weights format (little-endian):
  magic (0x4D4C5032), d, H1, H2, C (int32)
  T[d][256][H1] (float32), b1[H1], W1[H1][H2], b2[H2], W2[H2][C], b3[C]"""
import json, math, struct, sys

import numpy as np

# Fixed architecture (tuned on the tuning split)
H1, H2 = 32, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-feature encoding (all ordinal -> z-score)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)  # (n, d)
    n, k = Z.shape  # k = d (each feature contributes 1 dim after encoding)

    # Split for tuning (last 20% in file order)
    split = int(0.8 * n)
    idx_train, idx_tune = np.arange(split), np.arange(split, n)
    Z_tr, y_tr = Z[idx_train], y[idx_train]
    Z_tune, y_tune = Z[idx_tune], y[idx_tune]

    # Initialize parameters
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W1_2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W2 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W1_2, b2, W2, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_acc, best_params = -1.0, None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_tr)))):
        order = rng.permutation(len(Z_tr))
        for s in range(0, len(Z_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W1_2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W2 + b3
            g = sg(logits, yy)
            # Backward
            gh2 = g @ W2.T * (a2 > 0)
            gh1 = gh2 @ W1_2.T * (a1 > 0)
            grads = [
                z.T @ gh1 + L2 * W1,
                gh1.sum(0),
                h1.T @ gh2 + L2 * W1_2,
                gh2.sum(0),
                h2.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # Evaluate on tuning split
        a1 = Z_tune @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W1_2 + b2
        h2 = np.maximum(a2, 0)
        logits = h2 @ W2 + b3
        pred = logits.argmax(1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best hyperparameters (here we just keep the best snapshot)
    W1, b1, W1_2, b2, W2, b3 = best_params

    # Build per-feature lookup tables T[j][byte][H1] = E_j[byte] @ W1[:,:]
    T = []
    off = 0
    for E in enc:
        # E is (256,1), W1 is (k, H1) where k = d (each feature one dim)
        T.append((E.astype(np.float32) @ W1[off:off + 1, :]).astype(np.float32))  # (256, H1)
        off += 1

    # Pack weights
    magic = 0x4D4C5032  # 'MLP2'
    hdr = struct.pack("<5i", magic, d, H1, H2, C)
    out = bytearray(hdr)
    out += np.stack(T).astype("<f4").tobytes()      # d x 256 x H1
    out += b1.astype("<f4").tobytes()               # H1
    out += W1_2.astype("<f4").tobytes()             # H1 x H2
    out += b2.astype("<f4").tobytes()               # H2
    out += W2.astype("<f4").tobytes()               # H2 x C
    out += b3.astype("<f4").tobytes()               # C
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp2s inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0..9).
 * Weights layout (little-endian):
 *   int32 magic(0x4D4C5032), d, H1, H2, C
 *   float32 T[d][256][H1], b1[H1], W1[H1][H2], b2[H2], W2[H2][C], b3[C] */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W1 = b1 + H1;
    const float *b2 = W1 + (long)H1 * H2;
    const float *W2 = b2 + H2;
    const float *b3 = W2 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* First hidden layer: h1 = ReLU( sum_j T[j][xi[j]] + b1 ) */
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += tj[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        /* Second hidden layer: h2 = ReLU( h1 @ W1 + b2 ) */
        for (int v = 0; v < H2; v++) h2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w1u = W1 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w1u[v];
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        /* Output layer: logits = h2 @ W2 + b3 */
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w2v = W2 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w2v[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```