```hypothesis
Family: label-poly2-local (linear model on 64 pixels + 112 adjacent products).
Why: Local pixel interactions capture stroke continuity and corners in 8x8 digits.
The 176 features are fast to compute (≈4000 Ir/item) and should beat GBRT (0.9791).
Failure if dev accuracy < 0.975 or inference cost > 10000 Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# 4-connected neighbor pairs for 8x8 grid (112 pairs)
pairs = []
for r in range(8):
    for c in range(8):
        idx = r * 8 + c
        if r + 1 < 8:
            pairs.append((idx, (r + 1) * 8 + c))
        if c + 1 < 8:
            pairs.append((idx, r * 8 + c + 1))
D = 64 + len(pairs)  # 176

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(X, means, inv_stds):
    n = X.shape[0]
    Z = np.empty((n, D), dtype=np.float32)
    Xstd = (X - means) * inv_stds
    Z[:, :64] = Xstd
    for k, (i, j) in enumerate(pairs):
        Z[:, 64 + k] = Xstd[:, i] * Xstd[:, j]
    return Z

def train_logistic(Z, y, C, lr, l2, batch, max_epochs, rng):
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    rng = np.random.default_rng(SEED)
    configs = [(lr, l2) for lr in LR_GRID for l2 in L2_GRID]

    best_acc = -1.0
    best_W = best_b = None
    best_lr = best_l2 = None

    for idx, (lr, l2) in enumerate(configs):
        config_rng = np.random.default_rng(SEED + idx + 1)
        means = X[train_idx].mean(axis=0).astype(np.float32)
        stds = X[train_idx].std(axis=0).astype(np.float32)
        stds[stds == 0] = 1.0
        inv_stds = 1.0 / stds
        Z_train = expand(X[train_idx], means, inv_stds)
        Z_tune = expand(X[tune_idx], means, inv_stds)
        W, b = train_logistic(Z_train, y[train_idx], C, lr, l2, BATCH, MAX_EPOCHS, config_rng)
        scores = Z_tune @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y[tune_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_W, best_b = W.copy(), b.copy()
            best_lr, best_l2 = lr, l2

    # Retrain on all data
    final_rng = np.random.default_rng(SEED + 1000)
    means_all = X.mean(axis=0).astype(np.float32)
    stds_all = X.std(axis=0).astype(np.float32)
    stds_all[stds_all == 0] = 1.0
    inv_stds_all = 1.0 / stds_all
    Z_all = expand(X, means_all, inv_stds_all)
    best_W, best_b = train_logistic(Z_all, y, C, best_lr, best_l2, BATCH, MAX_EPOCHS, final_rng)

    # Write weights.bin: magic, d, D, C, means[64], inv_stds[64], W[C][D], b[C]
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, 64, D, C)
    out += means_all.astype("<f4").tobytes()
    out += inv_stds_all.astype("<f4").tobytes()
    out += best_W.T.astype("<f4").tobytes()  # (C, D)
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || D != 176 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 64L*4 + 64L*4 + (long)C*D*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *inv_stds = means + 64;
    const float *W = inv_stds + 64;           // size C*D
    const float *bias = W + (long)C * D;      // size C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // standardized pixels
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - means[j]) * inv_stds[j];
        }
        // adjacent products (4-connected)
        int p = 64;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                int idx = r * 8 + c;
                if (r + 1 < 8) {
                    int idx2 = (r + 1) * 8 + c;
                    feat[p++] = feat[idx] * feat[idx2];
                }
                if (c + 1 < 8) {
                    int idx2 = r * 8 + c + 1;
                    feat[p++] = feat[idx] * feat[idx2];
                }
            }
        }

        // compute scores
        for (int c = 0; c < C; c++) {
            float sum = bias[c];
            const float *wc = W + (long)c * D;
            for (int j = 0; j < D; j++) sum += feat[j] * wc[j];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```