```hypothesis
Family: label-binlinear. Each 0..16 pixel is binned into 4 buckets (0, 1–5, 6–10, 11–16) and one-hot encoded,
giving 64×4=256 binary features. A multinomial logistic regression (Adam, L2) is trained on this expanded
representation. The per-pixel non-linearity captures stroke/background thresholds that linear z-scoring misses,
while inference remains a tiny 64×4×10 lookup table. Expect dev accuracy >0.965 at ~6k Ir/item. If accuracy
≤0.961 (linear) or Ir/item >10k, the hypothesis fails.
```
```python
"""label-binlinear: per-pixel 4-bin one-hot + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x42494E4C ('BINL'), int32 d, bins, C; float32 T[d][bins][C]; float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
BINS = 4
# bin edges for values 0..16: [0], [1..5], [6..10], [11..16]
BIN_EDGES = np.array([0, 1, 6, 11, 17], dtype=np.uint8)  # exclusive upper bounds


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bin_encode(X):  # X: (n, d) uint8 0..16 -> (n, d*BINS) float32 one-hot
    n, d = X.shape
    # compute bin index for each pixel: 0,1,2,3
    # using searchsorted on right side (exclusive upper bounds)
    # but we can vectorize with simple arithmetic since edges are uniform-ish
    # Actually use digitize for clarity (deterministic)
    bin_idx = np.digitize(X, BIN_EDGES[1:-1], right=False)  # 0..3
    # one-hot: (n, d, BINS)
    Z = np.zeros((n, d, BINS), dtype=np.float32)
    Z[np.arange(n)[:, None], np.arange(d)[None, :], bin_idx] = 1.0
    return Z.reshape(n, d * BINS)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    Z = bin_encode(X)  # (n, d*BINS)
    n, k = Z.shape

    rng = np.random.default_rng(SEED)
    # init weights: Xavier for linear (fan_in=k)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: T[d][BINS][C] = W reshaped
    T = W.reshape(d, BINS, C).astype("<f4")
    bias = b.astype("<f4")
    magic = 0x42494E4C  # 'BINL'
    hdr = struct.pack("<4i", magic, d, BINS, C)
    out = hdr + T.tobytes() + bias.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-binlinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: 1 byte class index.
 * Weights: magic 0x42494E4C, int32 d, bins, C; float32 T[d][bins][C]; float32 bias[C]. */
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
    if (nw < 16 || hd[0] != 0x42494E4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], bins = hd[2], C = hd[3];
    if (C < 1 || C > 256 || bins != 4 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * bins * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);           // [d][bins][C]
    const float *bias = T + (long)d * bins * C;         // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            int bin = (v == 0) ? 0 : (v <= 5) ? 1 : (v <= 10) ? 2 : 3;
            const float *w = T + ((long)j * bins + bin) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```