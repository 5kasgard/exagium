```hypothesis
Family: label-rbf — RBF network with 30 k-means centers (fixed seed) on z-scored pixels, then logistic regression.
Why: Optdigits has non-linear class boundaries; RBF centers capture local structure better than global linear, with only ~2K FLOPs/item (vs ~5K for linear, ~9K for mlp16). Fixed centers + convex LR = deterministic, fast training.
Failure signal: Dev accuracy ≤ label-linear (0.961) or Ir/item > 10000.
```
```python
import json, math, struct, sys
import numpy as np

K = 30
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KM_ITERS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    centers = np.empty((K, d), np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for i in range(1, K):
        diff = X[:, None, :] - centers[:i][None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        min_dist2 = dist2.min(axis=1)
        probs = min_dist2 / min_dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
    for _ in range(max_iter):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        assign = dist2.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, np.int32)
        np.add.at(new_centers, assign, X)
        np.add.at(counts, assign, 1)
        empty = counts == 0
        if empty.any():
            for j in np.where(empty)[0]:
                new_centers[j] = X[rng.integers(n)]
                counts[j] = 1
        centers = new_centers / counts[:, None]
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    mean = X_raw.mean(axis=0).astype(np.float32)
    std = X_raw.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X_raw - mean) / std).astype(np.float32)

    centers = kmeans(Z, K, rng, KM_ITERS)

    diff = centers[:, None, :] - centers[None, :, :]
    dist2 = (diff * diff).sum(axis=2)
    tri = dist2[np.triu_indices(K, 1)]
    median_dist2 = np.median(tri) if len(tri) > 0 else 1.0
    gamma = np.float32(1.0 / (2.0 * median_dist2 + 1e-8))

    diff = Z[:, None, :] - centers[None, :, :]
    dist2 = (diff * diff).sum(axis=2)
    Phi = np.exp(-gamma * dist2).astype(np.float32)

    n, k = Phi.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            S = phi @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            grads = [phi.T @ G + L2 * W, G.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", gamma)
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 30 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float gamma = *ptr; ptr += 1;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr;

    long expected = 16 + 4L * (d + d + (long)K * d + 1 + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *center = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - center[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int u = 0; u < K; u++) {
                sum += phi[u] * W[(long)u * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```