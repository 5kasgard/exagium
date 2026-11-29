```hypothesis
Family: label-lda (Linear Discriminant Analysis with shared covariance).
Why: Optdigits pixels are ordinal 0–16 with similar scales; LDA's Gaussian assumption fits well, and shared covariance regularization helps with 2867 samples / 64 features. Deterministic, no hyperparameters beyond lambda (tuned on 20% holdout), O(d^3) train, O(d*C) inference via same table format as label-linear.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear, the family adds no value.
```

```python
import json, struct, sys
import numpy as np

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lda_train(X, y, C, lam):
    n, d = X.shape
    means = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        priors[c] = n_c / n
        if n_c > 0:
            means[c] = X[mask].mean(axis=0)
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Xc = X[mask] - means[c]
        Sigma += Xc.T @ Xc
    Sigma /= (n - C)
    Sigma_reg = Sigma + lam * np.eye(d)
    Sigma_inv = np.linalg.inv(Sigma_reg)
    W = Sigma_inv @ means.T
    biases = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mc = means[c]
        biases[c] = -0.5 * mc @ Sigma_inv @ mc + np.log(priors[c] + 1e-12)
    return W, biases


def lda_predict(X, W, biases):
    scores = X @ W + biases
    return scores.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_lam = LAMBDAS[0]
    best_acc = -1.0
    for lam in LAMBDAS:
        W, biases = lda_train(X_train, y_train, C, lam)
        pred = lda_predict(X_val, W, biases)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lam = lam

    W, biases = lda_train(X, y, C, best_lam)

    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            T[j, :, c] = np.arange(256, dtype=np.float32) * W[j, c]

    b1 = biases.astype(np.float32)
    H = 0
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```