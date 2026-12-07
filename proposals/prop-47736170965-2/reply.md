```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: Adult has 14 mixed-type features; pairwise interactions (e.g., education×occupation) are known to boost accuracy over linear models. A factorization machine with a small latent dimension (k=8) captures these interactions with O(d·k) parameters, keeping inference fast (≈2× label-linear cost). The model trains with Adam on cross-entropy, uses the same per-byte lookup tables as label-linear for deterministic encoding, and selects k on the 20% tuning split.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the family does not meet its goal.
```

```python
"""Factorization Machine for tabular label tasks (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored, categorical as one-hot (255=unseen→zero).
Trains FM with shared latent vectors across classes, per-class linear weights.
Selects latent dimension k on last 20% of train.in, then retrains on all train.
Exports per-byte lookup tables: magic 0x464D4C31, d_raw=14, k, C, LinTable[14][256][C], LatTable[14][256][k], bias[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the tuning split)
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS_SELECT = 15   # for k selection
EPOCHS_FINAL = 30    # for final training
CANDIDATE_K = [4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(card, X):
    """Return list of encoding matrices E_j (256 x D_j) and total D."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            # unseen (255) stays zero
        enc.append(E.astype(np.float32))
    return enc

def expand(enc, X):
    """Expand raw bytes X (n x d_raw) to Z (n x D) using enc."""
    n, d_raw = X.shape
    parts = [enc[j][X[:, j]] for j in range(d_raw)]
    return np.concatenate(parts, axis=1)

def softmax_cross_entropy_grad(scores, y):
    """scores: (B, C), y: (B,). Returns dL (B, C) = (P - one_hot) / B."""
    B = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    P = exp / exp.sum(axis=1, keepdims=True)
    P[np.arange(B), y] -= 1.0
    return P / B

def train_fm(Z, y, C, k, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    """Train FM on expanded data Z (n x D). Returns W_lin (D, C), V (D, k), b (C)."""
    n, D = Z.shape
    # Initialize
    W_lin = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W_lin, V, b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            B = len(yy)
            # Forward
            lin = z @ W_lin + b  # (B, C)
            s_v = z @ V          # (B, k)
            s_v_sq = (z**2) @ (V**2)  # (B, k)
            inter = 0.5 * ((s_v**2 - s_v_sq).sum(axis=1))  # (B,)
            scores = lin + inter[:, None]  # (B, C)
            # Loss gradient
            dL = softmax_cross_entropy_grad(scores, yy)  # (B, C)
            dL_sum = dL.sum(axis=1)  # (B,)
            # Gradients
            grad_W = z.T @ dL + l2 * W_lin
            grad_b = dL.sum(axis=0)
            # Gradient for V
            weighted_s = dL_sum[:, None] * s_v  # (B, k)
            term1 = z.T @ weighted_s  # (D, k)
            weighted_x_sq = dL_sum[:, None] * (z**2)  # (B, D)
            sum_weighted_x_sq = weighted_x_sq.sum(axis=0)  # (D,)
            term2 = V * sum_weighted_x_sq[:, None]  # (D, k)
            grad_V = term1 - term2 + l2 * V
            grads = [grad_W, grad_V, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W_lin, V, b

def evaluate(Z, y, W_lin, V, b):
    lin = Z @ W_lin + b
    s_v = Z @ V
    s_v_sq = (Z**2) @ (V**2)
    inter = 0.5 * ((s_v**2 - s_v_sq).sum(axis=1))
    scores = lin + inter[:, None]
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d_raw = card["input"]["bytes"]
    n = X.shape[0]

    # Build encoding on full training data (for final tables)
    enc = build_encoding(card, X)
    Z_full = expand(enc, X)

    # Split for tuning: last 20% in file order
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    Z_train = expand(enc, X_train)
    Z_tune = expand(enc, X_tune)

    rng = np.random.default_rng(SEED)
    best_k, best_acc = None, -1.0
    for k in CANDIDATE_K:
        r = np.random.default_rng(SEED)  # reset seed for each k
        W_lin, V, b = train_fm(Z_train, y_train, C, k, EPOCHS_SELECT, r)
        acc = evaluate(Z_tune, y_tune, W_lin, V, b)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # Retrain on full data with best_k
    r = np.random.default_rng(SEED)
    W_lin, V, b = train_fm(Z_full, y, C, best_k, EPOCHS_FINAL, r)

    # Build lookup tables: for each raw feature j and byte value 0..255,
    # compute contribution to linear scores (C) and latent vector (k).
    LinTable = np.zeros((d_raw, 256, C), dtype=np.float32)
    LatTable = np.zeros((d_raw, 256, best_k), dtype=np.float32)
    for j in range(d_raw):
        E = enc[j]  # (256, D_j)
        LinTable[j] = E @ W_lin[sum(enc[i].shape[1] for i in range(j)) : sum(enc[i].shape[1] for i in range(j+1))]
        LatTable[j] = E @ V[sum(enc[i].shape[1] for i in range(j)) : sum(enc[i].shape[1] for i in range(j+1))]

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d_raw, best_k, C)
    out = header
    out += LinTable.astype("<f4").tobytes()
    out += LatTable.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm.
 * ./infer weights.bin in.rec N
 * Each input record: d_raw bytes (14). Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_raw = hd[1], k = hd[2], C = hd[3];
    if (d_raw != 14 || C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d_raw * 256 * C + d_raw * 256 * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *LinTable = (const float *)(hd + 4);
    const float *LatTable = LinTable + d_raw * 256 * C;
    const float *bias = LatTable + d_raw * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d_raw); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }

        for (int j = 0; j < d_raw; j++) {
            unsigned char byte = xi[j];
            const float *lin_ptr = LinTable + (j * 256 + byte) * C;
            const float *lat_ptr = LatTable + (j * 256 + byte) * k;
            for (int c = 0; c < C; c++) scores[c] += lin_ptr[c];
            for (int u = 0; u < k; u++) {
                float v = lat_ptr[u];
                sum_v[u] += v;
                sum_v_sq[u] += v * v;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_v[u] * sum_v[u] - sum_v_sq[u];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```