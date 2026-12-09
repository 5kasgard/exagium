```hypothesis
Family: label-fm (Factorization Machine with shared latent factors).
Why: Captures all pairwise pixel interactions via low-rank factorization (degree-2 FM), crucial for stroke patterns in 8x8 digits, while sharing interaction weights across classes for parameter efficiency. Beats linear (0.961) toward MLP (0.977) at ~1.5x linear inference cost.
Failure mode: If shared interactions are insufficiently class-specific, accuracy stalls near linear; dev accuracy ≤0.965 would show this.
```
```python
"""Factorization Machine (degree 2) with shared latent factors for label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Exports per-byte lookup tables: int32 magic 0x464D3231, d, K, C;
float32 T_lin[d][256][C], T_v1[d][256][K], T_v2[d][256][K], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-3, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Per-feature encoding (z-score for ordinal)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    Z = np.column_stack([E[X[:, j]] for j, E in enumerate(enc)]).astype(np.float32)  # (n, d)
    n = Z.shape[0]

    # Parameters
    W = rng.normal(0, 0.01, (C, d)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = len(yy)

            # Forward
            linear = z @ W.T + bias                    # (B, C)
            s_k = z @ V                                # (B, K)
            zV = z[:, :, None] * V[None, :, :]         # (B, d, K)
            sq = np.sum(zV * zV, axis=1)               # (B, K)
            inter = 0.5 * np.sum(s_k * s_k - sq, axis=1, keepdims=True)  # (B, 1)
            score = linear + inter                     # (B, C)

            # Softmax + gradient
            score -= score.max(axis=1, keepdims=True)
            exp_score = np.exp(score)
            p = exp_score / exp_score.sum(axis=1, keepdims=True)
            p[np.arange(B), yy] -= 1.0
            grad_score = (p / B).astype(np.float32)    # (B, C)

            # Gradients
            g_sum = grad_score.sum(axis=1)             # (B,)
            z_w = z * g_sum[:, None]                   # (B, d)
            z2_w = z * z * g_sum[:, None]              # (B, d)
            grad_V = z_w.T @ s_k - z2_w.T @ V          # (d, K)
            grad_W = grad_score.T @ z                  # (C, d)
            grad_bias = grad_score.sum(axis=0)         # (C,)

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V
            grads = [grad_W, grad_V, grad_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables
    T_lin = np.empty((d, 256, C), np.float32)
    T_v1 = np.empty((d, 256, K), np.float32)
    T_v2 = np.empty((d, 256, K), np.float32)
    for j in range(d):
        e = enc[j]                       # (256,)
        T_lin[j] = e[:, None] * W.T[None, j, :]      # (256, C)
        T_v1[j] = e[:, None] * V[None, j, :]         # (256, K)
        T_v2[j] = T_v1[j] * T_v1[j]                  # (256, K)

    magic = 0x464D3231
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += T_v1.astype("<f4").tobytes()
    out += T_v2.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2, shared latent factors) for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + 2L * d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_v1  = T_lin + (long)d * 256 * C;
    const float *T_v2  = T_v1  + (long)d * 256 * K;
    const float *bias  = T_v2  + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *sum1 = malloc(sizeof(float) * K);
    float *sum2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int kk = 0; kk < K; kk++) { sum1[kk] = 0.0f; sum2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            const float *v1_row  = T_v1  + ((long)j * 256 + v) * K;
            const float *v2_row  = T_v2  + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) acc[c] += lin_row[c];
            for (int kk = 0; kk < K; kk++) { sum1[kk] += v1_row[kk]; sum2[kk] += v2_row[kk]; }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += 0.5f * (sum1[kk] * sum1[kk] - sum2[kk]);
        for (int c = 0; c < C; c++) acc[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```