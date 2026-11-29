```hypothesis
Family: label-mlp-tuned (small MLP with one hidden layer, hidden size tuned on validation split).
Why: The optdigits dataset has 64 ordinal pixel features; a linear model (label-linear) achieves 0.9613. Adding a single ReLU hidden layer captures non-linear interactions and should significantly improve accuracy, as evidenced by label-mlp16 (0.9770). Tuning the hidden size on the held-out 20% tuning split ensures a good trade-off between capacity and overfitting without using the dev set. The lookup-table inference format keeps CPU cost low.
Failure indication: If dev accuracy does not exceed 0.965 (beating label-linear) or if inference cost per item exceeds label-linear by more than 2x.
```

```python
"""label-mlp-tuned: MLP with one ReLU hidden layer, hidden size tuned on the last 20% of train.in.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weight format identical to label-linear (magic 0x54424C31, d, H, C, T[d][256][W], b1[W], (W2[H][C], b2[C]))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
HIDDEN_CANDIDATES = [8, 16, 32, 64]  # tuned on the last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, stats=None):
    """Return (Z, enc_tables, stats) where Z is float32 design matrix,
    enc_tables is list of per-feature 256 x dim tables, stats is (means, stds) for ordinal."""
    n, d = X.shape
    if fit:
        means = np.zeros(d, dtype=np.float64)
        stds = np.ones(d, dtype=np.float64)
        for j, t in enumerate(types):
            if t == "ordinal":
                v = X[:, j].astype(np.float64)
                means[j] = v.mean()
                stds[j] = v.std() or 1.0
        stats = (means, stds)
    else:
        means, stds = stats
    enc = []
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sd = means[j], stds[j]
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]
        else:
            # not used in this task (all ordinal)
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E.astype(np.float32))
    # Build Z by concatenating per-feature encodings
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc, stats


def train_mlp(Z, y, H, C, rng):
    """Train MLP with one hidden layer of size H (H>0). Returns (W1, b1, W2, b2)."""
    n, k = Z.shape
    W = H
    # Xavier initialization
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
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
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            gh = g @ W2.T
            gh *= (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(Z, y, params, H, C):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def build_lookup_tables(enc, W1, b1, H):
    """Construct T[d][256][W] and b1 for inference."""
    d = len(enc)
    W = H if H else W1.shape[1]
    T = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T.append((E @ W1[off:off + dim]).astype(np.float32))
        off += dim
    T = np.stack(T)  # d x 256 x W
    return T, b1.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]
    split = int(0.8 * n)  # first 80% train, last 20% tune (file order)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Compute encoding stats on training split only
    Z_train, enc, stats = encode_features(X_train, types, fit=True)
    Z_tune, _, _ = encode_features(X_tune, types, fit=False, stats=stats)

    best_H = None
    best_acc = -1.0
    best_params = None
    for H in HIDDEN_CANDIDATES:
        params = train_mlp(Z_train, y_train, H, C, rng)
        acc = evaluate(Z_tune, y_tune, params, H, C)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_params = params

    # Retrain on all data with best_H
    Z_all, enc_all, stats_all = encode_features(X, types, fit=True)
    final_params = train_mlp(Z_all, y_all, best_H, C, rng)
    W1, b1, W2, b2 = final_params

    # Build lookup tables
    T, b1_out = build_lookup_tables(enc_all, W1, b1, best_H)
    W = best_H if best_H else C

    # Write weights.bin
    magic = 0x54424C31
    d = X.shape[1]
    H = best_H
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1_out.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp-tuned inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class 0-9).
 * Weight format: magic 0x54424C31, d, H, C, T[d][256][W] (float32), b1[W], (W2[H][C], b2[C]) where W=H if H>0 else C.
 * Inference uses per-byte lookup tables for first layer, then ReLU, then linear output. */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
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
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *logits = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            logits = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```