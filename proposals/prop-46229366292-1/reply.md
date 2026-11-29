```hypothesis
label-lda: Linear Discriminant Analysis with pooled covariance and L2 regularization (tuned on last 20% of train). Optdigits pixels are approximately Gaussian per class with shared covariance, making LDA the Bayes-optimal linear classifier. Inference cost matches label-linear (640 FMA/item via 8-bit lookup tables). If dev accuracy ≤ 0.9613, the Gaussian/shared-covariance assumption fails for this data.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1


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
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = n // 5
    n_train = n - n_tune
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_va, y_va = X[n_train:], y[n_train:]

    classes = np.arange(C)
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    best_acc, best_lam = -1.0, lambdas[0]

    for lam in lambdas:
        priors = np.array([np.mean(y_tr == c) for c in classes], dtype=np.float64)
        means = np.array([X_tr[y_tr == c].mean(axis=0) if np.any(y_tr == c) else np.zeros(d) for c in classes], dtype=np.float64)
        centered = X_tr - means[y_tr]
        Sigma = (centered.T @ centered) / (n_train - C)
        Sigma_reg = Sigma + lam * np.eye(d)
        try:
            W = np.linalg.solve(Sigma_reg, means.T)  # (d, C)
        except np.linalg.LinAlgError:
            W = np.linalg.lstsq(Sigma_reg, means.T, rcond=None)[0]
        bias = -0.5 * np.sum(means * W.T, axis=1) + np.log(priors + 1e-12)
        scores = X_va.astype(np.float64) @ W + bias
        acc = np.mean(np.argmax(scores, axis=1) == y_va)
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # Retrain on all data
    priors = np.array([np.mean(y == c) for c in classes], dtype=np.float64)
    means = np.array([X[y == c].mean(axis=0) if np.any(y == c) else np.zeros(d) for c in classes], dtype=np.float64)
    centered = X - means[y]
    Sigma = (centered.T @ centered) / (n - C)
    Sigma_reg = Sigma + best_lam * np.eye(d)
    try:
        W = np.linalg.solve(Sigma_reg, means.T)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(Sigma_reg, means.T, rcond=None)[0]
    bias = -0.5 * np.sum(means * W.T, axis=1) + np.log(priors + 1e-12)

    # Lookup tables T[j][v][c] = v * W[j, c] for v=0..255
    v_vals = np.arange(256, dtype=np.float32)
    T = v_vals[None, :, None] * W[:, None, :].astype(np.float32)  # (d, 256, C)
    b1 = bias.astype(np.float32)

    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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