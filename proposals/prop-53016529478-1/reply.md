```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random hidden layer (100 ReLU units) with ridge-regression output weights.
Why: Random projections with nonlinear activation create a rich feature space; ridge regression finds optimal readout.
Optdigits 8x8 pixels suit random features; training is deterministic and fast (closed-form).
Failure: If dev accuracy ≤ 0.9791 or instructions/item ≥ 41743 (label-gbdt cost), the hypothesis is falsified.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
H = 100
LAMBDA = 1e-4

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)
    # Random first layer
    W1 = rng.normal(0, 1, (d, H)).astype(np.float32)
    b1 = rng.normal(0, 1, H).astype(np.float32)
    # Normalize input to [0,1]
    Xf = X.astype(np.float32) / 16.0
    # Compute hidden features with ReLU
    H_train = np.maximum(Xf @ W1 + b1, 0, dtype=np.float32)
    # One-hot encode labels
    Y = np.zeros((X.shape[0], C), dtype=np.float32)
    Y[np.arange(X.shape[0]), y] = 1.0
    # Add bias column for output bias
    H_train_bias = np.concatenate([H_train, np.ones((X.shape[0], 1), dtype=np.float32)], axis=1)
    # Ridge regression
    A = H_train_bias.T @ H_train_bias + LAMBDA * np.eye(H + 1, dtype=np.float32)
    B = H_train_bias.T @ Y
    sol = np.linalg.solve(A, B).astype(np.float32)
    W2 = sol[:H]
    b2 = sol[H]
    # Write weights
    magic = 0x454C4D31  # "ELM1"
    out = struct.pack("<4i", magic, d, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    long expected = 16L + 4L * ((long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int ii = 0; ii < d; ii++) {
                sum += (xi[ii] / 16.0f) * W1[(long)ii * H + j];
            }
            hidden[j] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++) {
                sum += hidden[j] * W2[(long)j * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```