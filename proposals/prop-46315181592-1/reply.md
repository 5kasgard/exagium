```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random projection to 128 ReLU units followed by a ridge-regressed linear output layer. The 8×8 pixel grid benefits from random non-linear features; closed-form training is deterministic and fast. If dev accuracy ≤ 0.965 (label-linear +0.004), the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameter grid (hidden units)
H_GRID = [32, 64, 128, 256]
SEED = 1
L2 = 1e-4
TUNING_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_params(X):
    """Return (mu, sd) for each column."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def encode(X, mu, sd):
    """Z-score each column."""
    return ((X - mu) / sd).astype(np.float32)


def make_random_weights(rng, d, H):
    """Xavier uniform for W1, zeros for b1."""
    W1 = rng.uniform(-1, 1, (d, H)).astype(np.float32) * math.sqrt(6.0 / d)
    b1 = np.zeros(H, np.float32)
    return W1, b1


def relu(x):
    return np.maximum(x, 0)


def train_output(H, X, Y, C, l2):
    """Ridge regression: (H^T H + λI) W = H^T Y. Returns W, b."""
    # add bias column to H
    H_ = np.hstack([X, np.ones((X.shape[0], 1), np.float32)])
    Y_onehot = np.eye(C, dtype=np.float32)[Y]
    A = H_.T @ H_ + l2 * np.eye(H_ .shape[1], dtype=np.float32)
    B = H_.T @ Y_onehot
    # solve A W = B
    WB = np.linalg.solve(A, B)
    W = WB[:-1]
    b = WB[-1]
    return W.astype(np.float32), b.astype(np.float32)


def accuracy(H, W, b, Y):
    logits = H @ W + b
    pred = logits.argmax(axis=1)
    return (pred == Y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # split tuning (last 20% in file order)
    n_tune = int(n * TUNING_FRAC)
    idx_tr = np.arange(n - n_tune)
    idx_tu = np.arange(n - n_tune, n)

    X_tr_raw, y_tr = X_bytes[idx_tr], y[idx_tr]
    X_tu_raw, y_tu = X_bytes[idx_tu], y[idx_tu]

    # z-score on training split
    mu, sd = zscore_params(X_tr_raw.astype(np.float64))
    X_tr = encode(X_tr_raw, mu, sd)
    X_tu = encode(X_tu_raw, mu, sd)

    rng_base = np.random.default_rng(SEED)

    best_H = None
    best_acc = -1.0
    best_W = best_b = None
    best_W1 = best_b1 = None

    for H in H_GRID:
        # deterministic per-H seed
        rng = np.random.default_rng(SEED + H)
        W1, b1 = make_random_weights(rng, d, H)

        # hidden activations
        H_tr = relu(X_tr @ W1 + b1)
        H_tu = relu(X_tu @ W1 + b1)

        W, b = train_output(H, H_tr, y_tr, C, L2)
        acc = accuracy(H_tu, W, b, y_tu)

        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_W, best_b = W, b
            best_W1, best_b1 = W1, b1

    # retrain on all data with best_H
    mu_full, sd_full = zscore_params(X_bytes.astype(np.float64))
    X_full = encode(X_bytes, mu_full, sd_full)
    H_full = relu(X_full @ best_W1 + best_b1)
    best_W, best_b = train_output(best_H, H_full, y, C, L2)

    # build lookup table T[j][v] = ((v - mu_j)/sd_j) * W1[j]
    T = np.zeros((d, 256, best_H), dtype=np.float32)
    for j in range(d):
        scaled = ((np.arange(256, dtype=np.float32) - mu_full[j]) / sd_full[j])[:, None]
        T[j] = scaled * best_W1[j][None, :]

    # write weights.bin
    magic = 0x454C4D31  # "ELM1"
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += best_b1.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;

        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
            for (int c = 0; c < C; c++) sc[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```