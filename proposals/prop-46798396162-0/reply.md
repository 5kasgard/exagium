```hypothesis
Family: label-gam (Generalized Additive Model with per-pixel 256-bin lookup tables per class).
Why: Optdigits pixels are 0–16 ordinal but have non-linear class relevance (e.g., ink saturation); a GAM learns arbitrary univariate shapes per pixel per class, strictly generalizing label-linear's linear z-scoring while keeping identical inference structure (sum of table lookups).
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 2× label-linear (~10k).
```
```python
"""label-gam: Generalized Additive Model for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Each input byte gets a 256-bin lookup table per class (float32). Scores = bias + sum_j table[j][x_j][c].
Trained with Adam on cross-entropy. Deterministic (seed 1), single thread.
Weights format: magic 0x47414D31 ('GAM1'), int32 d, H=0, C; float32 T[d][256][C], float32 b[C]."""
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


def softmax_grad(logits, y):
    """Return dL/dlogits for cross-entropy, shape (batch, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: T[d, 256, C], b[C]
    T = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mT, vT = np.zeros_like(T), np.zeros_like(T)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward: scores = b + sum_j T[j, xb[:,j], :]
            scores = b + np.sum(T[np.arange(d)[:, None], xb.T, :], axis=0)  # (batch, C)
            grad = softmax_grad(scores, yb)  # (batch, C)

            # Gradients
            # dL/dT[j, v, c] = sum_{i: xb[i,j]=v} grad[i, c]
            # dL/db[c] = sum_i grad[i, c]
            gT = np.zeros_like(T)
            for j in range(d):
                vals = xb[:, j]
                # scatter-add grad onto gT[j, vals, :]
                np.add.at(gT[j], vals, grad)
            gb = grad.sum(axis=0)

            # L2 regularization on T only (not bias)
            gT += L2 * T

            t += 1
            # Adam update
            mT = beta1 * mT + (1 - beta1) * gT
            vT = beta2 * vT + (1 - beta2) * (gT * gT)
            mT_hat = mT / (1 - beta1 ** t)
            vT_hat = vT / (1 - beta2 ** t)
            T -= LR * mT_hat / (np.sqrt(vT_hat) + eps)

            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Write weights
    magic = 0x47414D31  # 'GAM1'
    hdr = struct.pack("<4i", magic, d, 0, C)
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-gam inference: ./infer weights.bin in.rec N
 * GAM with per-byte 256-bin tables per class. Output: one byte class per record. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *tbl = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += tbl[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```