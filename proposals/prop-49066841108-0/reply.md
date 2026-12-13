```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression). The 8x8 digit pixels have strong spatial interactions (strokes, loops) that linear models miss; pairwise products capture these at low cost. With 2145 features (bias + 64 linear + 2080 quadratic) and Adam training, it should beat label-linear's 0.9613. Failure: if 2867 samples are too few for 21450 parameters (overfitting) or if inference cost (21k multiply-adds) exceeds budget.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
POLY_DEGREE = 2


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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Z-score each ordinal feature
    means = np.zeros(d, np.float64)
    stds = np.zeros(d, np.float64)
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            means[j] = mu
            stds[j] = sd
        else:
            means[j] = 0
            stds[j] = 1

    Z = (X.astype(np.float64) - means) / stds  # (n, d)

    # Build polynomial features up to degree 2: [1, z_1..z_d, z_i*z_j for i<=j]
    n = Z.shape[0]
    n_features = 1 + d + d * (d + 1) // 2
    Phi = np.zeros((n, n_features), dtype=np.float32)
    Phi[:, 0] = 1.0  # bias
    Phi[:, 1:1 + d] = Z.astype(np.float32)
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = Z[:, i] * Z[:, j]
            idx += 1

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (n_features, C)) * math.sqrt(6.0 / n_features)).astype(np.float32)
    params = [W]
    state = [(np.zeros_like(W), np.zeros_like(W))]

    def softmax_grad(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return (probs / len(y_batch)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            phi = Phi[idx_batch]
            yy = y[idx_batch]
            logits = phi @ W
            g = softmax_grad(logits, yy)
            grad = phi.T @ g + L2 * W
            t += 1
            m, v = state[0]
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, poly_degree, C, n_features; means[d], stds[d], W[n_features*C]
    out = struct.pack("<5i", 0x504F4C32, d, POLY_DEGREE, C, n_features)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], poly_degree = hd[2], C = hd[3], n_features = hd[4];
    if (poly_degree != 2 || C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + 8L * d + 4L * n_features * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds = means + d;
    const float *W = stds + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *features = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - means[j]) / stds[j];
        }

        features[0] = 1.0f;
        for (int j = 0; j < d; j++) {
            features[1 + j] = z[j];
        }
        int idx = 1 + d;
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                features[idx++] = z[i] * z[j];
            }
        }
        if (idx != n_features) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int f = 0; f < n_features; f++) {
                sum += features[f] * W[f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```