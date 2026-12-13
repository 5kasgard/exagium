```hypothesis
Family: label-mlp2s (two-layer MLP with 16 and 8 hidden units, ReLU).
Why: The optdigits pixels are ordinal 0–16; a small non-linear model can capture pixel interactions that a linear model misses. Two layers (64→16→8→10) add only ~1.2k parameters, keeping inference fast (≈2k multiply-adds) while providing enough capacity to surpass label-linear (0.9613). The same per-pixel z-score lookup table as label-linear makes the first layer a simple accumulation.
Failure signal: If dev accuracy ≤ 0.9613 or instructions/item > 2× label-linear, the extra depth does not pay off.
```

```python
"""label-mlp2s: two-hidden-layer MLP (16, 8 ReLU) with per-pixel z-score lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H1, H2 = 16, 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4D4C5032  # "MLP2"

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

    # per-pixel z-score encoding (all ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sigma).astype(np.float32)  # (n, d)

    n, k = Z.shape
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # forward
            h1_pre = z @ W1 + b1
            h1 = np.maximum(h1_pre, 0)
            h2_pre = h1 @ W2 + b2
            h2 = np.maximum(h2_pre, 0)
            logits = h2 @ W3 + b3

            # backward
            g3 = softmax_grad(logits, yy)
            gh2 = (g3 @ W3.T) * (h2_pre > 0)
            gh1 = (gh2 @ W2.T) * (h1_pre > 0)

            grads = [
                z.T @ gh1 + L2 * W1, gh1.sum(0),
                h1.T @ gh2 + L2 * W2, gh2.sum(0),
                h2.T @ g3 + L2 * W3, g3.sum(0)
            ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build per-pixel lookup table for first layer: L1[j, v, h] = ((v - mu[j]) / sigma[j]) * W1[j, h]
    L1 = np.empty((d, 256, H1), dtype=np.float32)
    for j in range(d):
        scaled = ((np.arange(256, dtype=np.float32) - mu[j]) / sigma[j])[:, None]  # (256,1)
        L1[j] = scaled * W1[j]  # (256, H1)

    # Pack weights: magic, d, H1, H2, C; then L1 (d*256*H1), b1, W2, b2, W3, b3 (all float32 little-endian)
    header = struct.pack("<5i", MAGIC, d, H1, H2, C)
    body = (
        L1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp2s inference: ./infer weights.bin in.rec N
 * Two hidden layers (16, 8 ReLU). Weights format: magic 0x4D4C5032, d, H1, H2, C;
 * float32 L1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 256 * H1 * 4 +
        (size_t)H1 * 4 +
        (size_t)H1 * H2 * 4 +
        (size_t)H2 * 4 +
        (size_t)H2 * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L1 = (const float *)(hd + 5);
    const float *b1 = L1 + (size_t)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (size_t)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (size_t)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_acc = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2_acc = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *out_acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: h1_acc = b1 + sum_j L1[j][xi[j]] */
        memcpy(h1_acc, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *lj = L1 + ((size_t)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) h1_acc[h] += lj[h];
        }
        for (int h = 0; h < H1; h++) h1[h] = h1_acc[h] > 0.0f ? h1_acc[h] : 0.0f;

        /* second layer: h2_acc = b2 + h1 @ W2 */
        memcpy(h2_acc, b2, H2 * sizeof(float));
        for (int h = 0; h < H1; h++) {
            float hv = h1[h];
            if (hv == 0.0f) continue;
            const float *w2 = W2 + (size_t)h * H2;
            for (int h2i = 0; h2i < H2; h2i++) h2_acc[h2i] += hv * w2[h2i];
        }
        for (int h2i = 0; h2i < H2; h2i++) h2[h2i] = h2_acc[h2i] > 0.0f ? h2_acc[h2i] : 0.0f;

        /* output layer: out_acc = b3 + h2 @ W3 */
        memcpy(out_acc, b3, C * sizeof(float));
        for (int h2i = 0; h2i < H2; h2i++) {
            float hv = h2[h2i];
            if (hv == 0.0f) continue;
            const float *w3 = W3 + (size_t)h2i * C;
            for (int c = 0; c < C; c++) out_acc[c] += hv * w3[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out_acc[c] > out_acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```