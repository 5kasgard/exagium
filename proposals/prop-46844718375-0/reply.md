```hypothesis
Family: label-fm (Factorization Machine). The 8x8 digit pixels have strong pairwise spatial correlations (strokes, loops) that a linear model misses. A factorization machine with k=8 latent factors per class captures all pairwise interactions in O(d*k) time using the FM trick, adding only ~23KB weights. It should beat label-linear (0.9613) on accuracy while staying near 10k Ir/item. If dev accuracy ≤ 0.962 or Ir/item > 25000, the approach does not pay off.
```
```python
"""Factorization Machine for label tasks with fixed-size ordinal byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x464D3100), d, k, C; float32 mean[d], std[d], bias[C], W[d][C], V[d][k][C]."""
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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-pixel z-score (ordinal types only per card)
    means = X.mean(axis=0).astype(np.float32)
    stds = X.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    Z = ((X.astype(np.float32) - means) / stds).astype(np.float32)  # (n, d)

    n = Z.shape[0]
    # Parameters
    bias = np.zeros(C, np.float32)
    W = (rng.normal(0, 0.01, (d, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, K, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    params = [bias, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # Forward: scores = bias + z @ W + 0.5 * sum_f ( (z @ V[:,f,:])^2 - z^2 @ V[:,f,:]^2 )
            lin = z @ W + bias  # (bsz, C)
            zv = z[:, :, None] * V[None, :, :, :]  # (bsz, d, K, C)
            s_f = zv.sum(axis=1)  # (bsz, K, C)
            ss_f = (zv * zv).sum(axis=1)  # (bsz, K, C)
            inter = 0.5 * ((s_f * s_f - ss_f).sum(axis=1))  # (bsz, C)
            scores = lin + inter  # (bsz, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_scores = probs / bsz  # (bsz, C)

            # Gradients
            grad_bias = grad_scores.sum(axis=0)  # (C,)
            grad_W = z.T @ grad_scores + L2 * W  # (d, C)

            # grad_V: dL/dV[j,f,c] = sum_i z_ij * ( s_ifc * grad_scores_ic - z_ij * V_jfc * grad_scores_ic )
            # = sum_i z_ij * grad_scores_ic * (s_ifc - z_ij * V_jfc)
            # Vectorized:
            # grad_scores: (bsz, C) -> (bsz, 1, C)
            # s_f: (bsz, K, C)
            # zv: (bsz, d, K, C)
            g = grad_scores[:, None, :]  # (bsz, 1, C)
            s_f_exp = s_f[:, :, None, :]  # wrong shape, need (bsz, K, C) broadcast
            # Actually: for each j: sum_i z_ij * g_ic * (s_ifc - z_ij * V_jfc)
            # Compute term = g * (s_f - zv)  -> (bsz, d, K, C)
            term = g[:, None, :, :] * (s_f[:, :, None, :] - zv)  # broadcasting: (bsz,1,K,C) * (bsz,d,K,C) -> (bsz,d,K,C)
            # Multiply by z_ij: z[:,:,None,None] * term -> (bsz,d,K,C)
            grad_V = (z[:, :, None, None] * term).sum(axis=0) + L2 * V  # (d, K, C)

            grads = [grad_bias, grad_W, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; mean[d], std[d], bias[C], W[d][C], V[d][K][C]
    magic = 0x464D3100  # 'FM1\0'
    out = struct.pack("<4i", magic, d, K, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (z-scored per pixel). Output: 1 byte class.
 * Weights: magic(0x464D3100), d, k, C; float32 mean[d], std[d], bias[C], W[d][C], V[d][k][C]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + (long)d * 2 * 4 + (long)C * 4 + (long)d * C * 4 + (long)d * K * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *bias = std + d;
    const float *W = bias + C;
    const float *V = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *s_f = malloc(sizeof(float) * K * C);
    float *ss_f = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part: bias + sum_j z_j * W[j,c]
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mean[j]) / std[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += z * wj[c];
        }

        // FM interaction: 0.5 * sum_f ( (sum_j z_j V[j,f,c])^2 - sum_j (z_j V[j,f,c])^2 )
        for (int fc = 0; fc < K * C; fc++) { s_f[fc] = 0.0f; ss_f[fc] = 0.0f; }
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mean[j]) / std[j];
            const float *vj = V + (long)j * K * C;
            for (int fc = 0; fc < K * C; fc++) {
                float v = z * vj[fc];
                s_f[fc] += v;
                ss_f[fc] += v * v;
            }
        }
        for (int fc = 0; fc < K * C; fc++) {
            scores[fc % C] += 0.5f * (s_f[fc] * s_f[fc] - ss_f[fc]);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```