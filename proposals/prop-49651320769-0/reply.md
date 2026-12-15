```hypothesis
Family: label-mlp2s (two-layer MLP with small hidden layers, table-optimized first layer). The 8x8 pixel inputs are ordinal and spatially structured; a first layer that learns per-pixel embeddings (via lookup tables) followed by two narrow ReLU layers can capture non-linear interactions more effectively than a single linear or one-hidden-layer model, while keeping inference cost low because only the first layer uses the fast table lookup. Hyperparameters (H1, H2, LR, L2, epochs) are chosen on the last 20% of train.in. If dev accuracy does not exceed label-linear (0.9613) or if inference cost exceeds ~15k Ir/item, the hypothesis fails.
```

```python
import json, math, struct, sys, os

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning split
H1_CHOICES = [16, 24, 32]
H2_CHOICES = [8, 12, 16]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 3e-4]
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


def preprocess(card, X):
    """Return encoded matrix Z (n, k) and list of per-feature encoding matrices E_j (256, d_j)."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc


def train_one(Ztr, ytr, Zva, yva, H1, H2, LR, L2):
    """Train on (Ztr, ytr), validate on (Zva, yva). Return (val_acc, params)."""
    n, k = Ztr.shape
    C = 10
    # Initialize weights
    W1 = (RNG.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (RNG.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (RNG.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return (probs / len(y)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            g3 = softmax_grad(logits, yy)
            # backward
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)
            g2 = (g3 @ W3.T) * (a2 > 0)
            grad_W2 = h1.T @ g2 + L2 * W2
            grad_b2 = g2.sum(0)
            g1 = (g2 @ W2.T) * (a1 > 0)
            grad_W1 = z.T @ g1 + L2 * W1
            grad_b1 = g1.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # validation accuracy
    a1 = Zva @ W1 + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    pred = logits.argmax(1)
    acc = (pred == yva).mean()
    return acc, params


def build_tables(enc, W1, H1):
    """Convert first-layer weights to per-feature lookup tables T[d][256][H1]."""
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    return np.stack(T)  # (d, 256, H1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # Split: last 20% for tuning
    split = int(n * 0.8)
    idx = np.arange(n)
    tr_idx, va_idx = idx[:split], idx[split:]
    Z, enc = preprocess(card, X)
    Ztr, ytr = Z[tr_idx], y[tr_idx]
    Zva, yva = Z[va_idx], y[va_idx]

    best_acc, best_cfg, best_params = -1, None, None
    for H1 in H1_CHOICES:
        for H2 in H2_CHOICES:
            for LR in LR_CHOICES:
                for L2 in L2_CHOICES:
                    acc, params = train_one(Ztr, ytr, Zva, yva, H1, H2, LR, L2)
                    if acc > best_acc:
                        best_acc, best_cfg, best_params = acc, (H1, H2, LR, L2), params
                    print(f"H1={H1} H2={H2} LR={LR} L2={L2} -> val_acc={acc:.4f}", file=sys.stderr)

    H1, H2, LR, L2 = best_cfg
    print(f"Best: H1={H1} H2={H2} LR={LR} L2={L2} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    Ztr_full, ytr_full = Z, y
    _, final_params = train_one(Ztr_full, ytr_full, Zva, yva, H1, H2, LR, L2)
    W1, b1, W2, b2, W3, b3 = final_params
    T = build_tables(enc, W1, H1)  # (d, 256, H1)

    # Write weights: magic, d, H1, H2, C, T, b1, W2, b2, W3, b3 (all float32 little-endian)
    d = card["input"]["bytes"]
    C = card["classes"]
    magic = 0x4D4C5032  # '2PLM'
    out = struct.pack("<5i", magic, d, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: table lookup sum */
        for (int h = 0; h < H1; h++) acc1[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) acc1[h] += t[h];
        }
        /* ReLU */
        for (int h = 0; h < H1; h++) if (acc1[h] < 0.0f) acc1[h] = 0.0f;

        /* second layer: dense */
        for (int h = 0; h < H2; h++) acc2[h] = b2[h];
        for (int u = 0; u < H1; u++) {
            float val = acc1[u];
            if (val == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int h = 0; h < H2; h++) acc2[h] += val * w[h];
        }
        /* ReLU */
        for (int h = 0; h < H2; h++) if (acc2[h] < 0.0f) acc2[h] = 0.0f;

        /* output layer */
        for (int c = 0; c < C; c++) scores[c] = b3[c];
        for (int h = 0; h < H2; h++) {
            float val = acc2[h];
            if (val == 0.0f) continue;
            const float *w = W3 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += val * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```