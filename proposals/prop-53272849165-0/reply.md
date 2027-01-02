```hypothesis
Family: label-gam2 (Generalized Additive Model with pairwise interactions, GA2M).
Why: Adult has 14 heterogeneous features with strong pairwise interactions (education×occupation, marital×sex, etc.). GA2M learns per-feature shape functions and selected 2D interaction tables via cyclic gradient boosting, capturing non-additive effects like trees but with O(d+K) table lookups at inference (no branching). Deterministic batch boosting on low-cardinality bins (256) is fast to train and yields calibrated probabilities.
Failure signal: Dev accuracy < 0.860 or inference > 5000 ins/item indicates insufficient interaction selection or boosting underfit.
```

```python
import json, math, struct, sys

import numpy as np

LR = 0.01
MAX_CYCLES = 300
PATIENCE = 15
K_INTERACTIONS = 20
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mutual_info(X, y, i, j):
    n = X.shape[0]
    idx = (X[:, i].astype(np.int32) << 8) | X[:, j].astype(np.int32)
    hist_y0 = np.bincount(idx[y == 0], minlength=65536).astype(np.float64)
    hist_y1 = np.bincount(idx[y == 1], minlength=65536).astype(np.float64)
    hist = hist_y0 + hist_y1
    mask = hist > 0
    if not np.any(mask):
        return 0.0
    p_x = hist[mask] / n
    p_y0 = hist_y0.sum() / n
    p_y1 = hist_y1.sum() / n
    p_x0 = hist_y0[mask] / n
    p_x1 = hist_y1[mask] / n
    eps = 1e-12
    mi = np.sum(p_x0 * np.log((p_x0 + eps) / ((p_x + eps) * (p_y0 + eps)))) + \
         np.sum(p_x1 * np.log((p_x1 + eps) / ((p_x + eps) * (p_y1 + eps))))
    return float(mi)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logistic_loss(y, pred):
    p = sigmoid(pred)
    eps = 1e-12
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert C == 2
    assert d == 14

    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    pairs = []
    mi_scores = []
    for i in range(d):
        for j in range(i + 1, d):
            mi = mutual_info(X_val, y_val, i, j)
            pairs.append((i, j))
            mi_scores.append(mi)
    pairs = np.array(pairs, dtype=np.uint8)
    mi_scores = np.array(mi_scores)
    top_k_idx = np.argsort(mi_scores)[-K_INTERACTIONS:][::-1]
    selected_pairs = pairs[top_k_idx]

    univ = np.zeros((d, 256), dtype=np.float32)
    bivar = np.zeros((K_INTERACTIONS, 256, 256), dtype=np.float32)

    pred_train = np.zeros(train_size, dtype=np.float32)
    pred_val = np.zeros(val_size, dtype=np.float32)

    best_val_loss = float('inf')
    best_cycle = 0
    no_improve = 0

    for cycle in range(MAX_CYCLES):
        for j in range(d):
            grad = y_train - sigmoid(pred_train)
            for v in range(256):
                mask = (X_train[:, j] == v)
                if np.any(mask):
                    avg_grad = grad[mask].mean()
                    update = LR * avg_grad
                    univ[j, v] += update
                    pred_train[mask] += update
                    pred_val[X_val[:, j] == v] += update

        for k, (i1, i2) in enumerate(selected_pairs):
            grad = y_train - sigmoid(pred_train)
            idx_train = (X_train[:, i1].astype(np.int32) << 8) | X_train[:, i2].astype(np.int32)
            idx_val = (X_val[:, i1].astype(np.int32) << 8) | X_val[:, i2].astype(np.int32)

            bin_sums = np.bincount(idx_train, weights=grad, minlength=65536)
            bin_counts = np.bincount(idx_train, minlength=65536)
            avg_grad = bin_sums / (bin_counts + 1e-8)
            avg_grad_2d = avg_grad.reshape(256, 256).astype(np.float32)

            update_2d = LR * avg_grad_2d
            bivar[k] += update_2d

            pred_train += update_2d[X_train[:, i1], X_train[:, i2]]
            pred_val += update_2d[X_val[:, i1], X_val[:, i2]]

        val_loss = logistic_loss(y_val, pred_val)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_cycle = cycle
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    univ = np.zeros((d, 256), dtype=np.float32)
    bivar = np.zeros((K_INTERACTIONS, 256, 256), dtype=np.float32)
    pred_full = np.zeros(n, dtype=np.float32)

    for cycle in range(best_cycle + 1):
        for j in range(d):
            grad = y - sigmoid(pred_full)
            for v in range(256):
                mask = (X[:, j] == v)
                if np.any(mask):
                    avg_grad = grad[mask].mean()
                    update = LR * avg_grad
                    univ[j, v] += update
                    pred_full[mask] += update

        for k, (i1, i2) in enumerate(selected_pairs):
            grad = y - sigmoid(pred_full)
            idx = (X[:, i1].astype(np.int32) << 8) | X[:, i2].astype(np.int32)
            bin_sums = np.bincount(idx, weights=grad, minlength=65536)
            bin_counts = np.bincount(idx, minlength=65536)
            avg_grad = bin_sums / (bin_counts + 1e-8)
            avg_grad_2d = avg_grad.reshape(256, 256).astype(np.float32)
            update_2d = LR * avg_grad_2d
            bivar[k] += update_2d
            pred_full += update_2d[X[:, i1], X[:, i2]]

    magic = 0x47414D32
    K = K_INTERACTIONS
    out = struct.pack("<4I", magic, d, K, C)
    out += selected_pairs.tobytes()
    out += univ.astype("<f4").tobytes()
    out += bivar.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    uint32_t magic = hd[0];
    if (magic != 0x47414D32) { fprintf(stderr, "bad weights: magic %08x\n", magic); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2) { fprintf(stderr, "bad weights: C=%d\n", C); return 3; }
    if (d != 14) { fprintf(stderr, "bad weights: d=%d\n", d); return 3; }

    long expected = 16L + 2L*K + 4L*d*256 + 4L*K*256*256;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    uint8_t *pairs = (uint8_t *)(wb + 16);
    float *univ = (float *)(wb + 16 + 2*K);
    float *bivar = (float *)(wb + 16 + 2*K + 4L*d*256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_rec[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = 0.0f;
        for (int j = 0; j < d; j++) {
            logit += univ[j * 256 + xi[j]];
        }
        for (int k_idx = 0; k_idx < K; k_idx++) {
            int i1 = pairs[2*k_idx];
            int i2 = pairs[2*k_idx + 1];
            logit += bivar[k_idx * 65536 + xi[i1] * 256 + xi[i2]];
        }

        out_rec[0] = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, out_rec, 1);
    }
    return 0;
}
```