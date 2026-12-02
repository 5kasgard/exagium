```hypothesis
Family: label-gam (Generalized Additive Model).
Why: The adult dataset has ordinal features (age, hours-per-week, etc.) whose relationship with income is non-monotonic. Label-linear forces a linear effect in quantile space; label-gam uses a free 256-entry lookup table per feature per class, capturing any univariate shape. Inference cost is identical to label-linear (one table lookup per feature per class). Training uses Adam with L2 regularization on the full training set.
Failure: If dev accuracy does not exceed label-linear's 0.8524, the added flexibility does not help or overfits.
```

```python
"""label-gam: Generalized Additive Model for tabular label tasks.
Each feature (ordinal or categorical) gets a 256 x C lookup table trained directly.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x47414D31  # "GAM1"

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
    y = np.frombuffer(b"".join(records(sys.argv[3])), dtype=np.uint8)
    n, d = X.shape
    C = card["classes"]
    assert C == 2, "only binary classification supported"

    rng = np.random.default_rng(SEED)
    # T[d, 256, C], b[C]
    T = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_T, v_T = np.zeros_like(T), np.zeros_like(T)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # forward: logits = b + sum_j T[j, xb[:,j], :]
            logits = np.tile(b, (B, 1)).astype(np.float32)
            for j in range(d):
                logits += T[j, xb[:, j], :]

            # softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # gradient wrt logits
            grad = probs
            grad[np.arange(B), yb] -= 1.0
            grad /= B

            # gradients for parameters
            g_b = grad.sum(axis=0)
            g_T = np.zeros_like(T)
            for j in range(d):
                np.add.at(g_T[j], xb[:, j], grad)
            g_T += L2 * T
            g_b += L2 * b

            # Adam update
            t += 1
            m_T = 0.9 * m_T + 0.1 * g_T
            v_T = 0.999 * v_T + 0.001 * g_T * g_T
            m_T_hat = m_T / (1 - 0.9 ** t)
            v_T_hat = v_T / (1 - 0.999 ** t)
            T -= LR * m_T_hat / (np.sqrt(v_T_hat) + 1e-8)

            m_b = 0.9 * m_b + 0.1 * g_b
            v_b = 0.999 * v_b + 0.001 * g_b * g_b
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # write weights: magic, d, H=0, C; then T[d][256][C] (row-major), then b[C]
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gam inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: int32 magic=0x47414D31, d, H=0, C; float32 T[d][256][C]; float32 b[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (H != 0) { fprintf(stderr, "H must be 0\n"); return 3; }
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```