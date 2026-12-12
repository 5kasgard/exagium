```hypothesis
Family: label-pairlinear (linear on pixels + adjacent pairwise products). Optdigits 8x8 pixels have strong local correlations; adding horizontal/vertical neighbor products gives the model explicit 2nd-order spatial features without a hidden layer. Training is a single deterministic softmax regression (Adam, same schedule as label-linear) on 176 features (64 pixels + 56 horiz + 56 vert products). Inference: ~1760 FLOPs/item (vs 640 for label-linear), still far below MLP cost. Expect dev accuracy > 0.9613 (label-linear) with Ir/item ~15k. Failure: if accuracy ≤ 0.9613 or Ir/item > 25k.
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Build features: 64 pixels + 56 horizontal products + 56 vertical products
    X = X_bytes.astype(np.float32)
    horiz = []
    for r in range(8):
        for c in range(7):
            idx1 = r * 8 + c
            idx2 = r * 8 + c + 1
            horiz.append(X[:, idx1] * X[:, idx2])
    vert = []
    for r in range(7):
        for c in range(8):
            idx1 = r * 8 + c
            idx2 = (r + 1) * 8 + c
            vert.append(X[:, idx1] * X[:, idx2])
    horiz = np.column_stack(horiz) if horiz else np.zeros((n, 0))
    vert = np.column_stack(vert) if vert else np.zeros((n, 0))
    Z = np.concatenate([X, horiz, vert], axis=1).astype(np.float32)  # (n, 176)
    n, k = Z.shape
    assert k == 176

    # Standardize per feature
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights
    # Format: magic(4), n_feat(4), n_class(4), mean[176], std[176], W[176*10], b[10] all float32 little-endian
    magic = 0x50414952  # "PAIR"
    out = struct.pack("<3i", magic, k, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x50414952) { fprintf(stderr, "bad magic\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 176 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)k * 4 * 2 + (size_t)k * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 12);
    const float *std = mean + k;
    const float *W = std + k;
    const float *b = W + (size_t)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        // pixels
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // horizontal products (56)
        int idx = 64;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int i1 = r * 8 + c;
                int i2 = r * 8 + c + 1;
                feat[idx++] = feat[i1] * feat[i2];
            }
        }
        // vertical products (56)
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int i1 = r * 8 + c;
                int i2 = (r + 1) * 8 + c;
                feat[idx++] = feat[i1] * feat[i2];
            }
        }
        // standardize
        for (int j = 0; j < k; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        // scores = feat @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < k; j++) {
            float fj = feat[j];
            const float *wj = W + (size_t)j * C;
            for (int c = 0; c < C; c++) scores[c] += fj * wj[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```