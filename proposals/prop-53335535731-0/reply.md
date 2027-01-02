```hypothesis
Family: label-dct. Uses fixed DCT-II basis (first 16 coefficients) to project 64-byte windows into a low-dimensional spectral representation, then a linear classifier. Anomalies (spikes, level shifts, frequency changes) alter specific DCT coefficients more detectably than per-byte features. If dev accuracy does not exceed label-linear, the anomalies are not sufficiently separated in the chosen DCT subspace.
```

```python
import json, math, struct, sys

import numpy as np

K = 16  # number of DCT coefficients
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    # Compute DCT-II basis (K x d)
    n = np.arange(d)
    k = np.arange(K)[:, None]
    basis = np.cos(np.pi / d * (n + 0.5) * k).astype(np.float32)  # (K, d)

    # Convert X to float
    X = X_bytes.astype(np.float32)

    # Project: Z = X @ basis.T  (n, K)
    Z = X @ basis.T

    # Standardize features per column (using training set)
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    n_samples, n_feats = Z.shape
    assert n_feats == K

    rng = np.random.default_rng(SEED)
    # Linear classifier: W (K, C), b (C)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_samples))
    for _ in range(max_epochs):
        order = rng.permutation(n_samples)
        for s in range(0, n_samples, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    # Format: magic, K, C, d, then basis (K*d), mean (K), std (K), W (K*C), b (C)
    magic = 0x44435401  # 'DCT\x01'
    header = struct.pack("<4i", magic, K, C, d)
    out = header
    out += basis.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44435401) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2], d = hd[3];
    if (C < 1 || C > 256 || d != 64 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)K * d + K + K + (long)K * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *basis = (const float *)(hd + 4);
    const float *feat_mean = basis + (long)K * d;
    const float *feat_std = feat_mean + K;
    const float *W = feat_std + K;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute DCT features: features[k] = sum_n basis[k*d + n] * xi[n]
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *brow = basis + (long)kk * d;
            for (int n = 0; n < d; n++) {
                sum += brow[n] * (float)xi[n];
            }
            features[kk] = (sum - feat_mean[kk]) / feat_std[kk];
        }

        // Compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float f = features[kk];
            const float *wrow = W + (long)kk * C;
            for (int c = 0; c < C; c++) {
                scores[c] += f * wrow[c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```