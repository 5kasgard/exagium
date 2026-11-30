```hypothesis
Family: label-localpoly (logistic regression with adjacent-pixel interactions).
Why: Optdigits pixels are spatially correlated; adding 112 pairwise products (horizontal + vertical neighbors) gives a degree-2 polynomial that captures local shape without exploding feature count (176 total). Linear models on this expanded space should beat plain linear (0.9613) and approach MLP accuracy, while inference stays fast (176×10 multiply-adds per item).
Failure signal: If dev accuracy ≤ 0.962 or instructions/item exceed 2× label-linear, the extra features don't pay off.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]          # 64
    rng = np.random.default_rng(SEED)

    # ordinal z-scoring per pixel
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z_base = ((X.astype(np.float64) - mu) / sd).astype(np.float32)   # n x 64

    # build interaction features: horizontal (56) + vertical (56)
    n = X.shape[0]
    Z = np.empty((n, 176), dtype=np.float32)
    Z[:, :64] = Z_base
    col = 64
    # horizontal neighbors
    for i in range(8):
        for j in range(7):
            idx1 = i * 8 + j
            idx2 = i * 8 + j + 1
            Z[:, col] = Z_base[:, idx1] * Z_base[:, idx2]
            col += 1
    # vertical neighbors
    for i in range(7):
        for j in range(8):
            idx1 = i * 8 + j
            idx2 = (i + 1) * 8 + j
            Z[:, col] = Z_base[:, idx1] * Z_base[:, idx2]
            col += 1
    assert col == 176

    k = 176
    # Xavier init
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, n_feat, C, mu[64], sd[64], W[176*10], b[10]
    magic = 0x4C4F4350  # 'LOCALPOLY' truncated
    out = struct.pack("<4i", magic, d, 176, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-localpoly inference: logistic regression with adjacent-pixel interactions.
 * weights.bin format (little-endian):
 *   int32 magic (0x4C4F4350)
 *   int32 d (64)
 *   int32 n_feat (176)
 *   int32 C (10)
 *   float32 mu[64]
 *   float32 sd[64]
 *   float32 W[n_feat * C]  (row-major: feature x class)
 *   float32 b[C]
 */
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
    if (nw < 16 || hd[0] != 0x4C4F4350) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 176 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * (d + d + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_base = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize base features
        for (int j = 0; j < d; j++) {
            z_base[j] = (xi[j] - mu[j]) / sd[j];
        }
        // copy base
        memcpy(z, z_base, d * sizeof(float));
        int col = d;
        // horizontal interactions
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int idx1 = r * 8 + c;
                int idx2 = r * 8 + c + 1;
                z[col++] = z_base[idx1] * z_base[idx2];
            }
        }
        // vertical interactions
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int idx1 = r * 8 + c;
                int idx2 = (r + 1) * 8 + c;
                z[col++] = z_base[idx1] * z_base[idx2];
            }
        }
        // compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float zf = z[f];
            if (zf == 0.0f) continue;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += zf * wf[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(z_base); free(z); free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```