```hypothesis
Family: label-ts-linear (time-series linear with raw, first-difference, second-difference features).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global deviations in the sinusoid; they are amplified in first/second differences. A linear model on these 189 features captures them with ~400 parameters. Inference costs ~200 multiply-adds per item, far below an MLP.
Failure: If dev accuracy ≤ label-linear, or instructions per item > 2× label-linear.
```

```python
"""label-ts-linear: linear model on raw + first/second differences for 64-byte time series.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-5]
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


def compute_features(X):  # X: (n, 64) uint8 -> (n, 189) float32
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    # raw
    feat = [x]
    # first differences (63)
    feat.append(x[:, 1:] - x[:, :-1])
    # second differences (62)
    d1 = feat[1]
    feat.append(d1[:, 1:] - d1[:, :-1])
    return np.concatenate(feat, axis=1).astype(np.float32)


def train_logreg(Z, y, C, lr, l2, epochs, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gradW = z.T @ g + l2 * W
            gradb = g.sum(0)
            t += 1
            # Adam
            mW = 0.9 * mW + 0.1 * gradW
            vW = 0.999 * vW + 0.001 * gradW * gradW
            mb = 0.9 * mb + 0.1 * gradb
            vb = 0.999 * vb + 0.001 * gradb * gradb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # feature matrix
    Z_all = compute_features(X)
    n_all = Z_all.shape[0]
    F = Z_all.shape[1]
    assert F == 189

    # validation split (last 20%)
    n_val = n_all // 5
    n_tr = n_all - n_val
    Z_tr, y_tr = Z_all[:n_tr], y[:n_tr]
    Z_val, y_val = Z_all[n_tr:], y[n_tr:]

    # normalize on train split
    mean = Z_tr.mean(axis=0)
    std = Z_tr.std(axis=0)
    std[std == 0] = 1.0
    Z_tr_n = (Z_tr - mean) / std
    Z_val_n = (Z_val - mean) / std

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_tr_n, y_tr, C, lr, l2, epochs, rng)
            # evaluate on val
            S = Z_val_n @ W + b
            pred = S.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2

    # retrain on full data with best hyperparams
    mean_full = Z_all.mean(axis=0)
    std_full = Z_all.std(axis=0)
    std_full[std_full == 0] = 1.0
    Z_all_n = (Z_all - mean_full) / std_full
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    W, b = train_logreg(Z_all_n, y, C, best_lr, best_l2, epochs_full, rng)

    # write weights: magic, d, F, C; mean[F], std[F], W[F*C], b[C]
    magic = 0x54534C31  # "TSL1"
    out = struct.pack("<4i", magic, d, F, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ts-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x54534C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 189 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected_floats = 2L * F + (long)F * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[189];
    float score[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // raw features
        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        // first differences (63)
        for (int j = 0; j < d - 1; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // second differences (62)
        for (int j = 0; j < d - 2; j++) feat[64 + 63 + j] = feat[64 + j + 1] - feat[64 + j];

        // normalize and compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) score[c] += val * W[(long)f * C + c];
        }

        out_byte = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```