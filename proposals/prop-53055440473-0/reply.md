```hypothesis
Family: label-elm (Extreme Learning Machine). A single hidden layer with random weights (fixed seed) and ReLU activations, followed by a ridge-regression output layer trained in closed form. The random projection expands the 64 pixel counts into a higher-dimensional space where classes become linearly separable. On optdigits, ELMs often match MLP accuracy with much faster training (no backprop) and deterministic weights. Inference is two dense matrix multiplies (64×H + H×10), which should cost ~20k Ir/item – well below label-gbdt's 41k. If dev accuracy falls below 0.975 or Ir/item exceeds 50k, the approach does not beat the target.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameter search space
H_CANDIDATES = [50, 100, 200, 300, 500]
LAMBDA_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
BASE_SEED = 12345
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)

    # normalize per feature on the training portion (will redo on full later)
    X_train = X[train_idx].astype(np.float32)
    X_tune = X[tune_idx].astype(np.float32)
    y_train = y[train_idx]
    y_tune = y[tune_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_n = (X_train - mean) / std
    X_tune_n = (X_tune - mean) / std

    # one-hot targets
    Y_train = np.zeros((len(y_train), C), np.float32)
    Y_train[np.arange(len(y_train)), y_train] = 1.0
    Y_tune = np.zeros((len(y_tune), C), np.float32)
    Y_tune[np.arange(len(y_tune)), y_tune] = 1.0

    best_acc = -1.0
    best_H = None
    best_lambda = None
    best_W_h = None
    best_b_h = None
    best_W_out = None
    best_b_out = None

    for H in H_CANDIDATES:
        # generate random hidden weights with a seed derived from H
        rng = np.random.default_rng(BASE_SEED + H)
        W_h = rng.normal(0, 1.0 / math.sqrt(d), size=(H, d)).astype(np.float32)
        b_h = rng.normal(0, 0.1, size=H).astype(np.float32)

        # hidden activations
        H_train = relu(X_train_n @ W_h.T + b_h)  # (n_train, H)
        H_tune = relu(X_tune_n @ W_h.T + b_h)

        # add bias column
        H_train_b = np.hstack([H_train, np.ones((H_train.shape[0], 1), np.float32)])
        H_tune_b = np.hstack([H_tune, np.ones((H_tune.shape[0], 1), np.float32)])

        for lam in LAMBDA_CANDIDATES:
            # ridge regression: (H_b^T H_b + lambda I) W = H_b^T Y
            A = H_train_b.T @ H_train_b
            A[np.diag_indices_from(A)] += lam
            B = H_train_b.T @ Y_train
            try:
                W_out_b = np.linalg.solve(A, B).astype(np.float32)  # (H+1, C)
            except np.linalg.LinAlgError:
                continue
            W_out = W_out_b[:H, :]
            b_out = W_out_b[H, :]

            # evaluate on tune
            scores = H_tune_b @ W_out_b
            pred = np.argmax(scores, axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lambda = lam
                best_W_h = W_h.copy()
                best_b_h = b_h.copy()
                best_W_out = W_out.copy()
                best_b_out = b_out.copy()

    print(f"Best H={best_H}, lambda={best_lambda}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparameters
    X_all = X.astype(np.float32)
    y_all = y
    mean_all = X_all.mean(axis=0)
    std_all = X_all.std(axis=0)
    std_all[std_all == 0] = 1.0
    X_all_n = (X_all - mean_all) / std_all

    H_all = relu(X_all_n @ best_W_h.T + best_b_h)
    H_all_b = np.hstack([H_all, np.ones((H_all.shape[0], 1), np.float32)])
    Y_all = np.zeros((n, C), np.float32)
    Y_all[np.arange(n), y_all] = 1.0

    A = H_all_b.T @ H_all_b
    A[np.diag_indices_from(A)] += best_lambda
    B = H_all_b.T @ Y_all
    W_out_b = np.linalg.solve(A, B).astype(np.float32)
    W_out_final = W_out_b[:best_H, :]
    b_out_final = W_out_b[best_H, :]

    # write weights.bin
    # magic 0x454C4D01 ("ELM1" little-endian), d, H, C
    magic = 0x454C4D01
    header = struct.pack("<4i", magic, d, best_H, C)
    # mean[d], std[d]
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes()
    # W_h[H, d] row-major
    body += best_W_h.astype("<f4").tobytes()
    # b_h[H]
    body += best_b_h.astype("<f4").tobytes()
    # W_out[C, H] row-major
    body += W_out_final.astype("<f4").tobytes()
    # b_out[C]
    body += b_out_final.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x454C4D01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 10 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 16
        + 4 * d * 2           // mean, std
        + 4 * (size_t)H * d   // W_h
        + 4 * H               // b_h
        + 4 * (size_t)C * H   // W_out
        + 4 * C;              // b_out
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_h  = ptr; ptr += (size_t)H * d;
    const float *b_h  = ptr; ptr += H;
    const float *W_out = ptr; ptr += (size_t)C * H;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and compute hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b_h[h];
            const float *wh = W_h + (size_t)h * d;
            for (int j = 0; j < d; j++) {
                float val = (xi[j] - mean[j]) / std[j];
                sum += val * wh[j];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *wout = W_out + (size_t)c * H;
            for (int h = 0; h < H; h++) sum += hidden[h] * wout[h];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```