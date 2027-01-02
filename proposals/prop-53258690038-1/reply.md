```hypothesis
We propose a "wide-and-deep" model family (label-wide-deep) that combines a linear model on per-value features (wide) with a shallow neural network on learned embeddings (deep). This architecture is known to excel on tabular data with mixed categorical/numeric features (like Adult) by memorizing frequent feature-value interactions via the wide part while generalizing via the deep part. It should beat GBDT (0.8664) because it captures both memorization and generalization, and its inference cost is low (O(d*(C+E) + E*H + H*C) per item). If dev accuracy does not exceed 0.8664 or instructions per item exceed label-gbdt's 7570, the hypothesis fails.
```

```python
"""Wide & Deep family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x57444545, d, E, H, C; float32 wide[d][256][C], emb[d][256][E],
         W1[E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    (16, 32, 1e-3), (16, 64, 1e-3),
    (32, 32, 3e-3), (32, 64, 3e-3),
]
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 30
FINAL_EPOCHS = 100
SEED = 1
MAGIC = 0x57444545  # 'WDEE'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()

def train_model(X, y, d, C, E, H, lr, epochs, rng, params=None):
    n = X.shape[0]
    if params is None:
        # Initialize
        wide = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
        emb  = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
        W1   = rng.normal(0, math.sqrt(2.0/E), (E, H)).astype(np.float32)
        b1   = np.zeros(H, np.float32)
        W2   = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
        b2   = np.zeros(C, np.float32)
    else:
        wide, emb, W1, b1, W2, b2 = params

    # Adam state
    state = {}
    for name, arr in [("wide", wide), ("emb", emb), ("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
        state[name] = (np.zeros_like(arr), np.zeros_like(arr))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = len(idx)

            # Forward
            wide_logits = np.zeros((bsize, C), np.float32)
            emb_sum     = np.zeros((bsize, E), np.float32)
            for j in range(d):
                v = xb[:, j]
                wide_logits += wide[j, v]
                emb_sum     += emb[j, v]

            hidden_pre = emb_sum @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            deep_logits = hidden @ W2 + b2
            logits = wide_logits + deep_logits

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            dlogits = probs / bsize

            # Gradients
            d_wide_logits = dlogits
            d_deep_logits = dlogits

            # Wide gradients
            grad_wide = np.zeros_like(wide)
            for j in range(d):
                v = xb[:, j]
                np.add.at(grad_wide[j], v, d_wide_logits)

            # Deep gradients
            dW2 = hidden.T @ d_deep_logits
            db2 = d_deep_logits.sum(0)
            dhidden = d_deep_logits @ W2.T
            dhidden_pre = dhidden * (hidden_pre > 0)
            dW1 = emb_sum.T @ dhidden_pre
            db1 = dhidden_pre.sum(0)
            demb_sum = dhidden_pre @ W1.T

            grad_emb = np.zeros_like(emb)
            for j in range(d):
                v = xb[:, j]
                np.add.at(grad_emb[j], v, demb_sum)

            # L2 regularization
            grad_wide += L2 * wide
            grad_emb  += L2 * emb
            dW1       += L2 * W1
            dW2       += L2 * W2

            # Adam update
            t += 1
            for name, param, grad in [
                ("wide", wide, grad_wide),
                ("emb",  emb,  grad_emb),
                ("W1",   W1,   dW1),
                ("b1",   b1,   db1),
                ("W2",   W2,   dW2),
                ("b2",   b2,   db2),
            ]:
                m, v = state[name]
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return wide, emb, W1, b1, W2, b2

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y   = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_hyper = None

    for E, H, lr in GRID:
        # Derive a seed for this combo to keep initialization deterministic across runs
        combo_seed = hash((E, H, lr)) & 0xFFFFFFFF
        combo_rng = np.random.default_rng(combo_seed)
        params = train_model(train_X, train_y, d, C, E, H, lr, GRID_EPOCHS, combo_rng)
        wide, emb, W1, b1, W2, b2 = params

        # Evaluate on tuning split
        wide_logits = np.zeros((tune_X.shape[0], C), np.float32)
        emb_sum = np.zeros((tune_X.shape[0], E), np.float32)
        for j in range(d):
            v = tune_X[:, j]
            wide_logits += wide[j, v]
            emb_sum += emb[j, v]
        hidden_pre = emb_sum @ W1 + b1
        hidden = np.maximum(hidden_pre, 0)
        deep_logits = hidden @ W2 + b2
        logits = wide_logits + deep_logits
        acc = accuracy(logits, tune_y)
        if acc > best_acc:
            best_acc = acc
            best_hyper = (E, H, lr)
            best_params = params
        print(f"  E={E} H={H} lr={lr:.0e} -> tune acc={acc:.4f}")

    E, H, lr = best_hyper
    print(f"Best: E={E} H={H} lr={lr:.0e} (tune acc={best_acc:.4f})")

    # Retrain on full data
    full_rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, d, C, E, H, lr, FINAL_EPOCHS, full_rng, best_params)
    wide, emb, W1, b1, W2, b2 = final_params

    # Save weights
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += wide.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Wide & Deep inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x57444545) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 20
        + 4L * d * 256 * C
        + 4L * d * 256 * E
        + 4L * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *wide = (const float *)(hd + 5);
    const float *emb  = wide + (long)d * 256 * C;
    const float *W1   = emb  + (long)d * 256 * E;
    const float *b1   = W1   + (long)E * H;
    const float *W2   = b1   + H;
    const float *b2   = W2   + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *wide_logits = calloc(C, sizeof(float));
    float *emb_sum     = calloc(E, sizeof(float));
    float *hidden      = malloc(H * sizeof(float));
    float *deep_logits = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(wide_logits, 0, C * sizeof(float));
        memset(emb_sum, 0, E * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *w = wide + ((long)j * 256 + v) * C;
            const float *e = emb  + ((long)j * 256 + v) * E;
            for (int c = 0; c < C; c++) wide_logits[c] += w[c];
            for (int eidx = 0; eidx < E; eidx++) emb_sum[eidx] += e[eidx];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            deep_logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (wide_logits[c] + deep_logits[c] > wide_logits[best] + deep_logits[best])
                best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```