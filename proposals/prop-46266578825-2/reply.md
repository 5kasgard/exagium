```hypothesis
Tied embeddings across the 16 context positions share statistical strength for each byte value,
reducing parameters from 266K (label-linear) to ~20K (D=16) while preserving the fast
table-lookup inference. The model learns a single 256×D embedding table, concatenates the
16 looked-up vectors, and applies a linear layer to 65 classes. During export the
embedding×output product is precomputed into the same 16×256×65 table used by label-linear,
so inference cost is identical. Expect dev accuracy > 0.34; if ≤ 0.3375 the factorization
is too restrictive.
```

```python
"""Tied-embedding linear model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Trains a shared 256×D embedding for all 16 positions, then a linear layer to 65 classes.
Hyperparameter D chosen on last 20% of train.in (tuning split), then retrained on all data.
Exports the precomputed 16×256×65 table in the label-linear format (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = [8, 16, 32, 64]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_val, y_val, D, rng, epochs):
    """Train on (X_tr, y_tr), return validation accuracy."""
    n_tr, d = X_tr.shape
    C = 65
    # Xavier init
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (d * D, C)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # Embedding lookup: (B, d, D)
            X_emb = E[Xb].reshape(-1, d * D)  # (B, d*D)
            logits = X_emb @ W + b  # (B, C)
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dlogits = (probs / len(yb)).astype(np.float32)

            # Gradients
            dW = X_emb.T @ dlogits + L2 * W
            db = dlogits.sum(axis=0)
            dX_emb = dlogits @ W.T  # (B, d*D)
            dX_emb = dX_emb.reshape(-1, d, D)  # (B, d, D)
            dE = np.zeros_like(E)
            for j in range(d):
                np.add.at(dE, Xb[:, j], dX_emb[:, j, :])
            grads = [dE, dW, db]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    X_val_emb = E[X_val].reshape(-1, d * D)
    logits_val = X_val_emb @ W + b
    preds = logits_val.argmax(axis=1)
    return (preds == y_val).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))

    best_acc, best_D, best_params = -1, D_CANDIDATES[0], None
    for D in D_CANDIDATES:
        rng_seed = np.random.default_rng(SEED + D)  # deterministic per D
        acc, params = train_eval(X_tr, y_tr, X_val, y_val, D, rng_seed, epochs)
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, params

    # Retrain on full data with best_D
    rng_full = np.random.default_rng(SEED + best_D)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    _, final_params = train_eval(X, y, X[:1], y[:1], best_D, rng_full, epochs_full)  # dummy val
    E, W, b = final_params

    # Build T table: [d, 256, C]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        Wj = W[j * best_D:(j + 1) * best_D]  # (D, C)
        T[j] = E @ Wj  # (256, C)

    # Write weights.bin in label-linear format (H=0)
    magic, H = 0x54424C31, 0
    W = C  # width
    header = struct.pack("<4i", magic, d, H, C)
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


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