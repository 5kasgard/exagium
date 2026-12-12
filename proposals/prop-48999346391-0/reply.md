```hypothesis
We propose "label-elm" (Extreme Learning Machine): a single hidden layer with fixed random weights (sigmoid activation) and analytically solved output weights via ridge regression. The random projection creates a rich non-linear feature space where a linear classifier can capture complex boundaries in the 8x8 digit data. Hyperparameters (hidden size) are chosen on the tuning split (last 20% of train.in) then retrained on all data. If dev accuracy does not exceed label-linear's 0.9613, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 12345
LAMBDA = 1e-3
CANDIDATE_H = [50, 100, 150, 200, 300]  # hidden sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    # Preprocess: ordinal z-scoring (all features are ordinal per card)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)

    # Split: last 20% for tuning (validation), first 80% for training during tuning
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_val, y_val = X_norm[val_idx], y[val_idx]

    # One-hot encode labels
    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_val = np.eye(C, dtype=np.float32)[y_val]

    best_H = CANDIDATE_H[0]
    best_acc = -1.0
    best_W = best_b = best_beta = None

    for H in CANDIDATE_H:
        rng = np.random.default_rng(SEED + H)
        # Random input weights and biases
        W = rng.uniform(-1, 1, (d, H)).astype(np.float32) * math.sqrt(6.0 / d)
        b = rng.uniform(-1, 1, H).astype(np.float32)

        # Hidden layer activations
        H_train = 1.0 / (1.0 + np.exp(-(X_train @ W + b)))  # (n_train, H)
        H_val = 1.0 / (1.0 + np.exp(-(X_val @ W + b)))      # (n_val, H)

        # Ridge regression: solve (H_train.T @ H_train + lambda I) beta = H_train.T @ Y_train
        A = H_train.T @ H_train + LAMBDA * np.eye(H, dtype=np.float32)
        B = H_train.T @ Y_train
        try:
            beta = np.linalg.solve(A, B)  # (H, C)
        except np.linalg.LinAlgError:
            continue

        # Validation accuracy
        scores_val = H_val @ beta
        pred_val = scores_val.argmax(axis=1)
        acc = (pred_val == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_W, best_b, best_beta = W, b, beta

    # Retrain on full data with best_H
    rng = np.random.default_rng(SEED + best_H)
    W = rng.uniform(-1, 1, (d, best_H)).astype(np.float32) * math.sqrt(6.0 / d)
    b = rng.uniform(-1, 1, best_H).astype(np.float32)
    H_full = 1.0 / (1.0 + np.exp(-(X_norm @ W + b)))
    A = H_full.T @ H_full + LAMBDA * np.eye(best_H, dtype=np.float32)
    B = H_full.T @ np.eye(C, dtype=np.float32)[y]
    beta = np.linalg.solve(A, B)

    # Write weights.bin
    # Format: magic(0x454C4D01), d, H, C, lambda, mean[d], std[d], W[d*H], b[H], beta[H*C] (all float32 little-endian)
    magic = 0x454C4D01  # "ELM1"
    header = struct.pack("<5i", magic, d, best_H, C, 0)  # last int unused, but we'll put lambda as float later
    # We'll pack lambda as float after the ints, but for simplicity we'll write lambda as float32 after header.
    # Let's do: header = magic, d, H, C; then lambda (float32); then mean, std, W, b, beta.
    out = bytearray()
    out += struct.pack("<4i", magic, d, best_H, C)
    out += struct.pack("<f", LAMBDA)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += beta.astype("<f4").tobytes()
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
    if (nw < 4*4 + 4) { fprintf(stderr, "bad weights\n"); return 3; }

    // Parse header
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x454C4D01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], H = hdr[2], C = hdr[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hdr + 4);
    float lambda = *ptr++;  // unused in inference
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W = ptr; ptr += (long)d * H;
    float *b = ptr; ptr += H;
    float *beta = ptr; ptr += (long)H * C;

    // Validate total size
    long expected = 4*4 + 4 + (2*d + (long)d*H + H + (long)H*C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b[h];
            for (int j = 0; j < d; j++) {
                float xn = (xi[j] - mean[j]) / std[j];
                sum += xn * W[(long)j * H + h];
            }
            hidden[h] = 1.0f / (1.0f + expf(-sum));
        }

        // Compute output scores
        for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int h = 0; h < H; h++) s += hidden[h] * beta[(long)h * C + c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```