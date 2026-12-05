```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random hidden layer (128 ReLU units) with per-pixel z-score normalization, trained by ridge regression on one-hot targets. Should beat label-linear (0.9613) on optdigits because the random projection captures nonlinear pixel interactions while ridge regression avoids overfitting on 2867 samples. Failure: dev accuracy ≤ 0.962 or inference cost > 2× label-linear.
```
```python
import json, struct, sys
import numpy as np

H = 128
SEED = 1
LAMBDA = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    X_f = X.astype(np.float64)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0

    Z = (X_f - mean) / std

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, 1/np.sqrt(d), size=(d, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    H_act = np.maximum(Z @ W1 + b1, 0).astype(np.float32)
    H_bias = np.hstack([H_act, np.ones((n, 1), np.float32)])

    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0

    A = H_bias.T @ H_bias
    A[np.diag_indices_from(A)] += LAMBDA
    A[-1, -1] -= LAMBDA
    B = H_bias.T @ Y

    W = np.linalg.solve(A, B).astype(np.float32)
    W2 = W[:H]
    b2 = W[H]

    magic = 0x454C4D31
    out = struct.pack("<4i", magic, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    long expected = 16
        + (long)d * 4 * 2
        + (long)d * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W1 = ptr; ptr += (long)d * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            z[j] = (xi[j] - mean[j]) / std[j];

        for (int w = 0; w < H; w++) {
            float sum = b1[w];
            for (int j = 0; j < d; j++)
                sum += z[j] * W1[(long)j * H + w];
            h[w] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int w = 0; w < H; w++)
                sum += h[w] * W2[(long)w * C + c];
            s[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```