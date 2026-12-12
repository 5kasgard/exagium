```hypothesis
Family: label-fm (degree-2 Factorization Machine, rank k=8). Optdigits pixels exhibit local correlations (strokes, loops) that linear models miss; FM adds pairwise interactions via low-rank factors (64×10×8=5120 params) capturing spatial structure without full quadratic blowup. Trained with Adam on cross-entropy, deterministic seed 1. Exports compact weights (bias, mean, inv_std, linear_w, latent_v) for fast inference: ~11k FLOPs/item. Expected: dev accuracy > 0.970 (beats label-linear 0.9613) at ~30k Ir/item (below label-gbdt 42k). Fails if accuracy ≤ 0.965 or Ir/item ≥ 50k.
```
```python
"""label-fm: Factorization Machine (degree 2, rank k) for fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3231, d, k, C; float32 bias[C], mean[d], inv_std[d], linear_w[d*C], latent_v[d*C*k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = X.shape[1]
    C = card["classes"]
    assert all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)

    # Standardize per feature
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = (X.astype(np.float32) - mean) * inv_std  # (n, d)

    # Parameters
    bias = np.zeros(C, np.float32)
    linear_w = (rng.normal(0, 0.01, (d, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    latent_v = (rng.normal(0, 0.01, (d, C, K)) * math.sqrt(2.0 / (d * K))).astype(np.float32)

    params = [bias, linear_w, latent_v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = z.shape[0]

            # Scores: (B, C)
            linear_scores = z @ linear_w                         # (B, C)
            f = np.einsum('bd,dck->bck', z, latent_v)            # (B, C, K)
            g = np.einsum('bd,dck->bck', z*z, latent_v*latent_v) # (B, C, K)
            inter = 0.5 * ((f*f - g).sum(axis=2))                # (B, C)
            scores = linear_scores + inter + bias                # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dscores = probs / B                                  # (B, C)

            # Gradients
            dbias = dscores.sum(axis=0)                          # (C,)
            dlinear_w = z.T @ dscores                            # (d, C)

            dinter = dscores                                     # (B, C)
            A = dinter[:, :, None] * f                           # (B, C, K)
            term1 = np.einsum('bd,bcu->dcu', z, A)               # (d, C, K)
            z2 = z * z
            Bmat = np.einsum('bd,bc->dc', z2, dinter)            # (d, C)
            term2 = latent_v * Bmat[:, :, None]                  # (d, C, K)
            dlatent_v = term1 - term2 + L2 * latent_v

            dlinear_w += L2 * linear_w

            grads = [dbias, dlinear_w, dlatent_v]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, k, C; then float32 arrays
    magic = 0x464D3231  # 'FM21'
    header = struct.pack("<4i", magic, d, K, C)
    body = (bias.astype("<f4").tobytes() +
            mean.astype("<f4").tobytes() +
            inv_std.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            latent_v.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Factorization Machine degree-2, rank K. Input: d bytes (ordinal). Output: 1 byte class. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 16 + 4L * (C + d + d + (long)d * C + (long)d * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *bias   = (const float *)(hd + 4);
    const float *mean   = bias + C;
    const float *invstd = mean + d;
    const float *lin_w  = invstd + d;                    // [d][C]
    const float *lat_v  = lin_w + (long)d * C;           // [d][C][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xj = (float *)malloc(sizeof(float) * d);
    float *f = (float *)malloc(sizeof(float) * K);
    float *g = (float *)malloc(sizeof(float) * K);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize input bytes
        for (int j = 0; j < d; j++) xj[j] = (xi[j] - mean[j]) * invstd[j];

        // Compute scores per class
        for (int c = 0; c < C; c++) {
            float acc = bias[c];
            // Linear part
            for (int j = 0; j < d; j++) acc += xj[j] * lin_w[(long)j * C + c];
            // Interaction part
            for (int u = 0; u < K; u++) { f[u] = 0.0f; g[u] = 0.0f; }
            for (int j = 0; j < d; j++) {
                float xv = xj[j];
                if (xv == 0.0f) continue;
                const float *vjc = lat_v + ((long)j * C + c) * K;
                for (int u = 0; u < K; u++) {
                    float val = vjc[u] * xv;
                    f[u] += val;
                    g[u] += val * val;
                }
            }
            for (int u = 0; u < K; u++) acc += 0.5f * (f[u] * f[u] - g[u]);
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```