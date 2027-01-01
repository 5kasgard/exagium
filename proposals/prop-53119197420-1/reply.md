```hypothesis
Family: label-rbfnet. An RBF network with k-means centers (K=40) and logistic regression output. RBF kernels suit the smooth pixel-space structure of 8x8 digits; k-means centers adapt to data density. Logistic regression on RBF features approximates an RBF kernel classifier. Expected: >0.98 accuracy at ~3000 instructions/item (vs gbdt 0.9791 at 41743). Failure: accuracy ≤0.979 or instruction count >10k due to expf overhead.
```
```python
import json, math, struct, sys

import numpy as np

SEED, K, MAX_KMEANS_ITER, L2, LR, EPOCHS, BATCH = 1, 40, 100, 1e-4, 0.1, 200, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter):
    n, d = X.shape
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for i in range(1, K):
        dist2 = np.full(n, np.inf, dtype=np.float32)
        for j in range(i):
            diff = X - centers[j]
            d2 = np.sum(diff * diff, axis=1)
            np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
    for _ in range(max_iter):
        dist2 = np.empty((n, K), dtype=np.float32)
        for j in range(K):
            diff = X - centers[j]
            dist2[:, j] = np.sum(diff * diff, axis=1)
        labels = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = labels[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for j in range(K):
            if counts[j] > 0:
                new_centers[j] /= counts[j]
            else:
                new_centers[j] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    rng = np.random.default_rng(SEED)
    centers = kmeans(X, K, rng, MAX_KMEANS_ITER)

    pairwise_d2 = []
    for i in range(K):
        for j in range(i + 1, K):
            diff = centers[i] - centers[j]
            pairwise_d2.append(np.sum(diff * diff))
    if pairwise_d2:
        median_d2 = np.median(pairwise_d2)
        gamma = np.float32(1.0 / (2.0 * median_d2) if median_d2 > 0 else 1.0)
    else:
        gamma = np.float32(1.0)

    Phi = np.empty((n, K), dtype=np.float32)
    for j in range(K):
        diff = X - centers[j]
        d2 = np.sum(diff * diff, axis=1)
        Phi[:, j] = np.exp(-gamma * d2)

    W = np.zeros((K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi = Phi[idx]
            yy = y[idx]

            scores = phi @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)

            grad_W = phi.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)

            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mW_hat = mW / (1 - 0.9**t)
            vW_hat = vW / (1 - 0.999**t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)

            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mb_hat = mb / (1 - 0.9**t)
            vb_hat = vb / (1 - 0.999**t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    magic = 0x5242464E
    out = struct.pack("<4if", magic, d, K, C, gamma)
    out += centers.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x5242464E) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1];
    int K = (int)hd[2];
    int C = (int)hd[3];
    float gamma = *(float *)(hd + 4);

    if (d != 64 || C != 10 || K <= 0 || K > 1000) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 + (size_t)K * d * 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *centers = (float *)(wb + 20);
    float *W = centers + (size_t)K * d;
    float *b = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            const float *c = centers + (size_t)j * d;
            for (int p = 0; p < d; p++) {
                float diff = (float)xi[p] - c[p];
                sum += diff * diff;
            }
            phi[j] = expf(-gamma * sum);
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < K; j++) {
                sum += phi[j] * W[(size_t)j * C + c];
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