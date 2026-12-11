```hypothesis
Family: label-targetlinear (Target Encoding + Linear). Ordinal features are z-scored; categorical features are replaced by smoothed target means (count-weighted average of class-1 rate per category, regularized toward global mean). A single logistic regression layer is trained on the 14 transformed features. This compresses high-cardinality categoricals into one predictive scalar each, reducing overfitting vs one-hot while preserving non-linear target dependence. Inference cost matches label-linear (14×2 adds). If dev accuracy ≤ 0.8524, target encoding adds no value over one-hot + L2 for this data scale.
```
```python
"""Target Encoding + Linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-score; categorical -> smoothed target mean per value.
Hyperparameter (smoothing alpha) chosen on last 20% of train.in (file order),
then retrained on all train.in. Exported in TBL1-compatible format (H=0)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
ALPHA_GRID = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]  # tuning grid


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_transforms(X, y, types, alpha):
    """Return transform matrices T[j][v] = scalar for feature j, value v."""
    n, d = X.shape
    global_mean = y.mean()
    T = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std() or 1.0
            Tj = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)
        else:
            # categorical: smoothed target mean per value
            counts = np.bincount(col, minlength=256).astype(np.float64)
            sums = np.bincount(col, weights=y, minlength=256)
            means = np.divide(sums, counts, out=np.full(256, global_mean, dtype=np.float64), where=counts > 0)
            smooth = (counts * means + alpha * global_mean) / (counts + alpha)
            Tj = smooth.astype(np.float32)
            # unseen (255) and never-seen values already get global_mean via smoothing
        T.append(Tj)
    return np.stack(T)  # [d, 256]


def train_logreg(Z, y, C, rng):
    """Adam on logistic regression. Z: [n, d], y: [n] int. Returns W[d, C], b[C]."""
    n, d = Z.shape
    W = np.zeros((d, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split last 20% for tuning (file order)
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Tune alpha
    best_alpha, best_acc = ALPHA_GRID[0], -1.0
    for alpha in ALPHA_GRID:
        T = compute_transforms(X_tr, y_tr, types, alpha)
        Z_tr = T[np.arange(d)[:, None], X_tr.T].T  # [n_tr, d]
        Z_va = T[np.arange(d)[:, None], X_va.T].T
        W, b = train_logreg(Z_tr, y_tr, C, np.random.default_rng(SEED))
        logits = Z_va @ W + b
        pred = logits.argmax(1)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Retrain on full data with best_alpha
    T = compute_transforms(X, y, types, best_alpha)
    Z = T[np.arange(d)[:, None], X.T].T
    W, b = train_logreg(Z, y, C, rng)

    # Bake into TBL1 format (H=0): T_out[j][v][c] = T[j][v] * W[j][c]
    W_out = np.empty((d, 256, C), np.float32)
    for j in range(d):
        W_out[j] = T[j][:, None] * W[j][None, :]  # [256, C]

    magic, H = 0x5447544C, 0  # "TGTL"
    out = struct.pack("<4i", magic, d, H, C)
    out += W_out.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Target Encoding + Linear (label-targetlinear): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: argmax class (first max wins).
 * Weights format: magic=0x5447544C ("TGTL"), int32 d, H=0, C; float32 T[d][256][C]; float32 b[C]. */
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
    if (nw < 16 || hd[0] != 0x5447544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```