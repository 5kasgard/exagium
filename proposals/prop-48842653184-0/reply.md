```hypothesis
Family: label-poly2 (degree-2 polynomial with adjacent-pixel interactions).
Why: The 8x8 digit images have strong local spatial structure; a linear model on raw pixels ignores pairwise interactions.
Adding products of horizontal and vertical neighbors captures edges/corners with only 112 extra features.
Training is still a single logistic regression (Adam, same budget as label-linear), so it stays fast and deterministic.
Failure signal: If dev accuracy does not exceed label-linear's 0.9613, the interactions are not helping or overfitting.
```

```python
"""label-poly2: logistic regression on pixels + adjacent pairwise products.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 10
    # feature indices: 0..63 = pixels, 64..175 = adjacent products (horizontal then vertical)
    nfeat = d + 112                     # 176

    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # build feature matrix (float32)
    X = np.empty((n, nfeat), dtype=np.float32)
    X[:, :d] = X_bytes.astype(np.float32)
    idx = d
    # horizontal neighbors
    for i in range(8):
        for j in range(7):
            X[:, idx] = X_bytes[:, i * 8 + j] * X_bytes[:, i * 8 + j + 1]
            idx += 1
    # vertical neighbors
    for i in range(7):
        for j in range(8):
            X[:, idx] = X_bytes[:, i * 8 + j] * X_bytes[:, (i + 1) * 8 + j]
            idx += 1
    assert idx == nfeat

    # normalize each feature to zero mean, unit variance (on training set)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    # Xavier init for normalized features
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            xb, yb = X[idx_batch], y[idx_batch]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for p, gr in zip(params, [grad_W, grad_b]):
                m, v = state[params.index(p)]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # absorb normalization into weights and bias
    W_abs = (W / std[:, None]).astype(np.float32)
    b_abs = (b - (mean / std) @ W).astype(np.float32)

    # write weights.bin: magic, nfeat, nclass, W_abs (row-major), b_abs
    magic = 0x504F4C59  # 'POLY'
    out = struct.pack("<3i", magic, nfeat, C)
    out += W_abs.astype("<f4").tobytes()
    out += b_abs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: one byte class (0..9). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 176 || nclass != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * ((long)nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 12);
    const float *b = W + (long)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[176], score[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* pixels */
        for (int f = 0; f < 64; f++) feat[f] = (float)xi[f];
        int idx = 64;
        /* horizontal products */
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                feat[idx++] = (float)xi[r * 8 + c] * (float)xi[r * 8 + c + 1];
            }
        }
        /* vertical products */
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                feat[idx++] = (float)xi[r * 8 + c] * (float)xi[(r + 1) * 8 + c];
            }
        }
        /* scores */
        for (int c = 0; c < nclass; c++) score[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            const float *wf = W + (long)f * nclass;
            float xf = feat[f];
            for (int c = 0; c < nclass; c++) score[c] += xf * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < nclass; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```