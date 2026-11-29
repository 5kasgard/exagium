```hypothesis
Family: label-poly2adj (linear model with adjacent pairwise interactions).
Why: Optdigits pixels have strong local spatial correlation; adding products of horizontal and vertical neighbors gives 112 extra features (56 each) that capture edges/strokes without the cost of a full polynomial expansion. A linear model on these 176 features should beat plain linear (label-linear) while staying fast.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear by >2×.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(X):
    """X: (n, 64) uint8 -> (n, 176) float32.
    0..63: original pixels
    64..119: horizontal adjacent products (row-major, 8 rows * 7 cols)
    120..175: vertical adjacent products (7 rows * 8 cols)
    """
    n = X.shape[0]
    Xf = X.astype(np.float32)
    out = np.empty((n, 176), dtype=np.float32)
    out[:, :64] = Xf
    # horizontal
    idx = 64
    for r in range(8):
        base = r * 8
        for c in range(7):
            out[:, idx] = Xf[:, base + c] * Xf[:, base + c + 1]
            idx += 1
    # vertical
    for r in range(7):
        for c in range(8):
            out[:, idx] = Xf[:, r * 8 + c] * Xf[:, (r + 1) * 8 + c]
            idx += 1
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 10

    Z = expand(X)            # (n, 176)
    n, d = Z.shape
    rng = np.random.default_rng(SEED)

    # per-feature z-score
    mu = Z.mean(axis=0, dtype=np.float64)
    sd = Z.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)

    # linear model
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d_orig=64, d_exp=176, C; then mu[176], sd[176], W[176*10], b[10] all float32 LE
    out = struct.pack("<4i", MAGIC, 64, 176, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], d_exp = hd[2], C = hd[3];
    if (d_orig != 64 || d_exp != 176 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (d_exp * 2 + d_exp * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d_exp;
    const float *W = sd + d_exp;
    const float *b = W + (long)d_exp * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d_exp);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_orig); return 3; }

        /* original pixels */
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];

        /* horizontal adjacent products */
        int idx = 64;
        for (int r = 0; r < 8; r++) {
            int base = r * 8;
            for (int c = 0; c < 7; c++) {
                feat[idx++] = (float)xi[base + c] * (float)xi[base + c + 1];
            }
        }
        /* vertical adjacent products */
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                feat[idx++] = (float)xi[r * 8 + c] * (float)xi[(r + 1) * 8 + c];
            }
        }

        /* normalize and compute scores */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d_exp; j++) {
            float f = (feat[j] - mu[j]) / sd[j];
            if (f != 0.0f) {
                const float *w = W + (long)j * C;
                for (int c = 0; c < C; c++) score[c] += f * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```