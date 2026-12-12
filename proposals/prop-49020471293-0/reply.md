```hypothesis
Family: label-binned (linear model on quantile-binned ordinal features). Each of the 64 pixels is split into 4 binary features using per-feature training quantiles (0.2, 0.4, 0.6, 0.8), yielding 256 binary features. A logistic regression with Adam (same hyperparams as label-linear) is trained on these. This captures per-pixel non-linearities (e.g. saturation) that z-scored linear models miss, while inference remains cheap: 256 comparisons + 2560 conditional adds per item. Expected to beat label-linear's 0.9613 dev accuracy. Failure: dev accuracy ≤ 0.9613.
```
```python
"""label-binned: linear model on quantile-binned ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each ordinal byte feature into K=4 binary features using per-feature
training quantiles at 0.2, 0.4, 0.6, 0.8. Trains logistic regression with Adam.
Weights format: magic 0x42494E31, d, K, C; float32 thresholds[d*K], W[d*K*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 4  # number of quantile bins per feature
QUANTILES = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Compute per-feature quantile thresholds
    thresholds = np.zeros((d, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j].astype(np.float64)
        thresholds[j] = np.quantile(vals, QUANTILES).astype(np.float32)

    # Build binary feature matrix: (x > thresh) for each feature and threshold
    B = np.zeros((X.shape[0], d * K), dtype=np.float32)
    for j in range(d):
        xj = X[:, j].astype(np.float32)
        for k in range(K):
            B[:, j * K + k] = (xj > thresholds[j, k]).astype(np.float32)

    n, m = B.shape  # m = d * K
    W = np.zeros((m, C), np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            b, yy = B[idx], y[idx]
            logits = b @ W + bias
            g = softmax_grad(logits, yy)
            grad_W = b.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, K, C; thresholds[d*K]; W[m*C]; bias[C]
    out = struct.pack("<4i", 0x42494E31, d, K, C)
    out += thresholds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-binned inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (ordinal). Each feature expanded to K binary features
 * via stored per-feature quantile thresholds. Linear model on d*K binary features.
 * Output: one byte class index (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x42494E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    int m = d * K;
    long expected = 16L + 4L * m + 4L * m * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *thresh = (const float *)(hd + 4);
    const float *W = thresh + m;
    const float *bias = W + (long)m * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = bias[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int kk = 0; kk < K; kk++) {
                float t = thresh[j * K + kk];
                if (v > t) {  // binary feature active
                    const float *w = W + (long)(j * K + kk) * C;
                    for (int c = 0; c < C; c++) score[c] += w[c];
                }
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```