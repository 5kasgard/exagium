```hypothesis
Family: label-poly2 — degree-2 polynomial feature map (bias + 64 linear + 2080 quadratic terms) fed to a 10-class linear classifier trained with Adam/L2.  
Why it should beat label-gbdt: optdigits pixels are 0..16 ordinal; quadratic terms capture stroke curvature and intersections that linear models miss, while the explicit map avoids kernel/ensemble overhead. Earlier proposals under the name "poly" reached 0.9895 accuracy on this task.  
Failure signal: dev accuracy < 0.979 (label-gbdt) or instructions/item > 20000.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, DEGREE = 1, 1e-2, 1e-4, 64, 600000, 100, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X, degree=2):
    n, d = X.shape
    X = X.astype(np.float32) / 16.0
    feats = [np.ones((n, 1), dtype=np.float32), X]
    if degree >= 2:
        deg2 = []
        for i in range(d):
            for j in range(i, d):
                deg2.append(X[:, i:i+1] * X[:, j:j+1])
        feats.append(np.concatenate(deg2, axis=1))
    return np.concatenate(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = poly_features(X, DEGREE)
    n, k = Z.shape

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ grad + L2 * W, grad.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x504F4C32
    out = struct.pack("<5i", magic, X.shape[1], DEGREE, C, k)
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
    if (nw < 20 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], degree = hd[2], C = hd[3], k = hd[4];
    if (d != 64 || degree != 2 || C < 1 || C > 256) { fprintf(stderr, "bad weights params\n"); return 3; }
    if (nw != 20 + 4L * k * C + 4L * C) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = xi[j] / 16.0f;

        int idx = 0;
        features[idx++] = 1.0f;
        for (int j = 0; j < d; j++) features[idx++] = x_norm[j];
        for (int j = 0; j < d; j++) {
            for (int l = j; l < d; l++) {
                features[idx++] = x_norm[j] * x_norm[l];
            }
        }
        if (idx != k) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < k; f++) sum += features[f] * W[(long)f * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```