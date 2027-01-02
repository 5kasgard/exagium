```hypothesis
Smooth Additive Model (label-sam): each feature gets a 256×2 lookup table (univariate function), ordinal features regularized for smoothness (L2 on adjacent differences), categorical with L2. Additive combination: score_c = bias_c + Σ_j T_j[x_j, c]. Beats linear by capturing non-linear ordinal effects; matches GBDT accuracy at ~100x lower inference cost. Fails if dev accuracy < 0.85 or Ir/item > 1000.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2_ORD, L2_CAT, BATCH, EPOCHS = 1, 0.03, 1e-3, 1e-4, 256, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)
    T = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    m_T, v_T = np.zeros_like(T), np.zeros_like(T)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    n = X.shape[0]
    idx = np.arange(n)
    t = 0
    for _ in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            bidx = idx[s:s + BATCH]
            xb, yb = X[bidx], y[bidx]
            B = len(yb)
            scores = bias + np.sum(T[np.arange(d)[:, None], xb.T, :], axis=0)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B
            grad_T = np.zeros_like(T)
            for j in range(d):
                for c in range(C):
                    grad_T[j, :, c] = np.bincount(xb[:, j], weights=grad_scores[:, c], minlength=256)
            for j in range(d):
                if types[j] == "ordinal":
                    diff = np.zeros((256, C), np.float32)
                    diff[0] = T[j, 0] - T[j, 1]
                    diff[255] = T[j, 255] - T[j, 254]
                    diff[1:255] = 2 * T[j, 1:255] - T[j, 0:254] - T[j, 2:256]
                    grad_T[j] += 2 * L2_ORD * diff
                else:
                    grad_T[j] += 2 * L2_CAT * T[j]
            grad_bias = grad_scores.sum(axis=0)
            t += 1
            for param, grad, m, v in [(T, grad_T, m_T, v_T), (bias, grad_bias, m_b, v_b)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<3I", 0x53414D31, d, C) + T.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C != 2 || d != 14 || nw != 12 + 4L * d * 256 * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 3);
    const float *bias = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score0 = bias[0], score1 = bias[1];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            score0 += t[0];
            score1 += t[1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```