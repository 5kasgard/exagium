```hypothesis
Extreme Learning Machine (ELM) with fixed random hidden layer (deterministic seed) and ridge-regularized output weights. For 8x8 digit images, random projections capture useful nonlinearities; training reduces to a single linear solve (O(nH² + H³)), making it orders of magnitude faster than backprop while often matching MLP accuracy. With H=256, inference cost ~17k ops/item, targeting >0.98 accuracy below label-gbdt's 41k Ir/item. Failure mode: if random features are insufficiently expressive, accuracy stalls near label-linear (0.96).
```

```python
import json, struct, sys
import numpy as np

H = 256
RIDGE = 1e-4
SEED = 1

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
    n = X.shape[0]

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, np.sqrt(2.0 / d), size=(d, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)

    H_pre = Z @ W1 + b1
    H_act = np.maximum(H_pre, 0)

    H_act_b = np.concatenate([H_act, np.ones((n, 1), dtype=np.float32)], axis=1)

    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    A = H_act_b.T @ H_act_b
    A[np.diag_indices_from(A)] += RIDGE
    B = H_act_b.T @ Y
    W_full = np.linalg.solve(A, B)

    W2 = W_full[:H].astype(np.float32)
    b2 = W_full[H].astype(np.float32)

    out = struct.pack("<4i", 0x454C4D31, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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

    long expected = 16 + 4L*d + 4L*d + 4L*d*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *mu = ptr; ptr += d;
    float *sd = ptr; ptr += d;
    float *W1 = ptr; ptr += (long)d * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *out = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < H; j++) h[j] = b1[j];
        for (int i_in = 0; i_in < d; i_in++) {
            float z = (xi[i_in] - mu[i_in]) / sd[i_in];
            const float *w = W1 + (long)i_in * H;
            for (int j = 0; j < H; j++) h[j] += z * w[j];
        }
        for (int j = 0; j < H; j++) if (h[j] < 0.0f) h[j] = 0.0f;

        for (int c = 0; c < C; c++) out[c] = b2[c];
        for (int j = 0; j < H; j++) {
            float hj = h[j];
            const float *w = W2 + (long)j * C;
            for (int c = 0; c < C; c++) out[c] += hj * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out[c] > out[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```