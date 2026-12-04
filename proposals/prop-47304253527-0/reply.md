```hypothesis
Family: label-poly2local (logistic regression on z-scored pixels + products of 210 spatially-adjacent pixel pairs).
Why: 8x8 digit recognition relies on local stroke patterns; pairwise products of neighboring pixels capture curvature and junctions that linear models miss. Convex training is deterministic and fast; inference computes 274 features (64 linear + 210 quadratic) and 10 dot products (~3k FLOPs), comparable to label-linear's table lookups.
Failure signal: dev accuracy ≤ 0.965 or instruction count > 15000/item.
```

```python
"""label-poly2local: logistic regression on z-scored pixels plus products of spatially-adjacent pairs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C32, d=64, n_pairs=210, C=10;
float32 inv_sigma[64], shift[64]; uint8 pairs[210][2]; float32 W[274][10] (row-major), b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"
D = 64
C = 10
# 8x8 grid neighbors: horizontal, vertical, diag-down-right, diag-down-left
PAIRS = []
for r in range(8):
    for c in range(7):
        PAIRS.append((r*8+c, r*8+c+1))  # horizontal
for r in range(7):
    for c in range(8):
        PAIRS.append((r*8+c, (r+1)*8+c))  # vertical
for r in range(7):
    for c in range(7):
        PAIRS.append((r*8+c, (r+1)*8+c+1))  # diag down-right
for r in range(7):
    for c in range(1, 8):
        PAIRS.append((r*8+c, (r+1)*8+c-1))  # diag down-left
assert len(PAIRS) == 210
N_FEAT = D + len(PAIRS)  # 274


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # z-score per pixel on training data
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sigma = Xf.std(axis=0)
    sigma[sigma == 0] = 1.0
    inv_sigma = (1.0 / sigma).astype(np.float32)
    shift = (-mu / sigma).astype(np.float32)

    # build feature matrix
    Z = np.empty((n, N_FEAT), dtype=np.float32)
    Xz = (Xf - mu) / sigma  # n x 64
    Z[:, :D] = Xz.astype(np.float32)
    for k, (i, j) in enumerate(PAIRS):
        Z[:, D + k] = Z[:, i] * Z[:, j]

    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((N_FEAT, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    pairs_arr = np.array(PAIRS, dtype=np.uint8).flatten()  # 420 bytes
    out = struct.pack("<4i", MAGIC, D, len(PAIRS), C)
    out += inv_sigma.tobytes() + shift.tobytes()
    out += pairs_arr.tobytes()
    out += W.astype("<f4").tobytes()  # row-major 274 x 10
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2local inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (pixel counts 0..16). Output: 1-byte class index per record.
 * Weights: magic 0x504F4C32, d=64, n_pairs=210, C=10;
 *   float32 inv_sigma[64], shift[64]; uint8 pairs[210][2]; float32 W[274][10], b[10]. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_pairs = hd[2], C = hd[3];
    if (d != 64 || n_pairs != 210 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    const int N_FEAT = d + n_pairs;  // 274
    long expected = 16L + 64L*4*2 + 210L*2 + (long)N_FEAT*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *inv_sigma = (const float *)(wb + 16);
    const float *shift = inv_sigma + 64;
    const uint8_t *pairs = (const uint8_t *)(shift + 64);
    const float *W = (const float *)(pairs + 420);
    const float *b = W + (long)N_FEAT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float feat[274];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // z-score
        for (int j = 0; j < 64; j++) {
            z[j] = xi[j] * inv_sigma[j] + shift[j];
        }
        // linear features
        memcpy(feat, z, 64 * sizeof(float));
        // quadratic features: products of neighbor pairs
        for (int p = 0; p < 210; p++) {
            int a = pairs[2*p], b_ = pairs[2*p+1];
            feat[64 + p] = z[a] * z[b_];
        }
        // scores = b + feat @ W
        memcpy(scores, b, 10 * sizeof(float));
        for (int f = 0; f < N_FEAT; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```