```hypothesis
Family: label-poly2 (multinomial logistic regression on degree-2 polynomial features).
Why: Optdigits pixels have local correlations (strokes, loops) that linear models miss; degree-2 products capture pairwise interactions without the cost of a hidden layer. The expanded feature space (2145) is still tiny, so Adam on the full polynomial design matrix trains in seconds and inference is a few thousand FLOPs/item.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-poly2: polynomial logistic regression for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C59, int32 d, M, C; float32 mean[d], std[d]; float32 W[M][C] row-major.
M = 1 + d + d*(d+1)//2 (bias, linear, quadratic with i<=j)."""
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
    d = X.shape[1]
    # All features are ordinal per card
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = (Xf - mu) / sd  # normalized, shape (n, d)

    # Build polynomial features: bias, linear, quadratic (i<=j)
    M = 1 + d + d * (d + 1) // 2
    n = Xn.shape[0]
    Phi = np.empty((n, M), dtype=np.float32)
    Phi[:, 0] = 1.0  # bias
    Phi[:, 1:1+d] = Xn
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Xn[:, i] * Xn[:, j]
            col += 1

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (M, C)) * math.sqrt(6.0 / M)).astype(np.float32)
    state_m = np.zeros_like(W)
    state_v = np.zeros_like(W)
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs.astype(np.float32) / len(y_idx)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi_b = Phi[idx]
            y_b = y[idx]
            logits = phi_b @ W
            g = softmax_grad(logits, y_b)
            grad = phi_b.T @ g + L2 * W
            t += 1
            state_m = 0.9 * state_m + 0.1 * grad
            state_v = 0.999 * state_v + 0.001 * grad * grad
            m_hat = state_m / (1 - 0.9 ** t)
            v_hat = state_v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<4i", magic, d, M, C)
    out += mu.astype(np.float32).tobytes()
    out += sd.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output: one byte class index.
 * Weights layout: magic(0x504F4C59), int32 d, M, C; float32 mean[d], std[d]; float32 W[M][C] row-major.
 * M = 1 + d + d*(d+1)/2. */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], M = hdr[2], C = hdr[3];
    if (d <= 0 || C <= 0 || C > 256 || M != 1 + d + d * (d + 1) / 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)M * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const float *W = std + d;  // [M][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Polynomial features
        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) phi[1 + j] = xn[j];
        int col = 1 + d;
        for (int ii = 0; ii < d; ii++) {
            for (int jj = ii; jj < d; jj++) {
                phi[col++] = xn[ii] * xn[jj];
            }
        }

        // Scores = phi^T W
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int m = 0; m < M; m++) {
            float phim = phi[m];
            const float *Wm = W + (size_t)m * C;
            for (int c = 0; c < C; c++) scores[c] += phim * Wm[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```