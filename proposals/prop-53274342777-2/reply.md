```hypothesis
Family: label-elm (Extreme Learning Machine). A single hidden layer with random fixed weights (deterministic seed) and ridge-regressed output weights. Random features capture non-linearities; ridge regression is fast and deterministic. On optdigits, ELM often matches MLP accuracy with far less inference cost. If it fails to beat label-gbdt (0.9791), it shows random features are insufficient for this dataset.
```

```python
import json, struct, sys

import numpy as np

SEED_BASE = 12345
CANDIDATE_H = [50, 100, 150, 200, 250, 300]
LAMBDA = 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    split = int(n * 0.8)
    indices = np.arange(n)
    train_idx, val_idx = indices[:split], indices[split:]

    best_H = CANDIDATE_H[0]
    best_acc = -1.0

    for H in CANDIDATE_H:
        mu = X[train_idx].mean(axis=0).astype(np.float32)
        sigma = X[train_idx].std(axis=0).astype(np.float32)
        sigma[sigma == 0] = 1.0
        X_train_norm = (X[train_idx] - mu) / sigma
        X_val_norm = (X[val_idx] - mu) / sigma

        rng = np.random.default_rng(SEED_BASE * H)
        W_in = rng.normal(0, 1, (d, H)).astype(np.float32)
        b_in = rng.normal(0, 1, H).astype(np.float32)

        H_train = np.maximum(X_train_norm @ W_in + b_in, 0).astype(np.float32)
        H_val = np.maximum(X_val_norm @ W_in + b_in, 0).astype(np.float32)

        Y_train = np.zeros((len(train_idx), C), np.float32)
        Y_train[np.arange(len(train_idx)), y[train_idx]] = 1.0

        H_train_b = np.hstack([H_train, np.ones((H_train.shape[0], 1), np.float32)])
        H_val_b = np.hstack([H_val, np.ones((H_val.shape[0], 1), np.float32)])
        A = H_train_b.T @ H_train_b + LAMBDA * np.eye(H + 1, dtype=np.float32)
        B = H_train_b.T @ Y_train
        W_out_b = np.linalg.solve(A, B)
        W_out = W_out_b[:H]
        b_out = W_out_b[H]

        scores_val = H_val_b @ W_out_b
        pred_val = scores_val.argmax(axis=1)
        acc = (pred_val == y[val_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_H = H

    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_norm = (X - mu) / sigma

    rng = np.random.default_rng(SEED_BASE * best_H)
    W_in = rng.normal(0, 1, (d, best_H)).astype(np.float32)
    b_in = rng.normal(0, 1, best_H).astype(np.float32)

    H_full = np.maximum(X_norm @ W_in + b_in, 0).astype(np.float32)
    H_full_b = np.hstack([H_full, np.ones((n, 1), np.float32)])

    Y_full = np.zeros((n, C), np.float32)
    Y_full[np.arange(n), y] = 1.0

    A = H_full_b.T @ H_full_b + LAMBDA * np.eye(best_H + 1, dtype=np.float32)
    B = H_full_b.T @ Y_full
    W_out_b = np.linalg.solve(A, B)
    W_out = W_out_b[:best_H]
    b_out = W_out_b[best_H]

    magic = 0x454C4D31
    out = struct.pack("<4i", magic, d, best_H, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W_in.astype("<f4").tobytes()
    out += b_in.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x454C4D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 10 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long total_floats = 2L*d + (long)d*H + H + (long)H*C + C;
    if (nw != 16 + 4*total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *floats = (float*)(wb + 16);
    float *mu = floats;
    float *sigma = mu + d;
    float *W_in = sigma + d;
    float *b_in = W_in + (long)d*H;
    float *W_out = b_in + H;
    float *b_out = W_out + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sigma[j];
        }
        for (int h = 0; h < H; h++) {
            float sum = b_in[h];
            for (int j = 0; j < d; j++) {
                sum += x_norm[j] * W_in[(long)j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W_out[(long)h * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```