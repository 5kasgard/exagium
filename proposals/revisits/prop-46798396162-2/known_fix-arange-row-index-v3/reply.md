```hypothesis
Family: label-fm (Factorization Machine, degree 2, rank K=4).
Why: Adult income has known feature interactions (e.g., education×occupation) that linear models miss. FM captures all pairwise interactions with O(d·K) parameters (d=14 features, K=4), adding only ~14K latent weights. Inference computes d·K ≈ 56 multiply-adds per item, faster than label-mlp16 and competitive with label-linear.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 719 (label-linear cost), the family does not improve on the baseline.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
K = 4
LR = 3e-3
L2_W = 1e-4
L2_V = 1e-4
BATCH = 256
EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2 and d == 14

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0 = v_w0 = 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)

            inter = np.zeros(B, dtype=np.float32)
            vals_cache = np.zeros((d, B, K), dtype=np.float32)
            for f in range(K):
                Vf = V[:, :, f]
                vals = Vf[np.arange(d), xb.T]
                vals_cache[:, :, f] = vals
                sum_f = np.sum(vals, axis=0)
                sum_sq = np.sum(vals * vals, axis=0)
                inter += 0.5 * (sum_f * sum_f - sum_sq)

            score = linear + inter
            p = 1.0 / (1.0 + np.exp(-score))
            grad = p - yb

            gw0 = np.mean(grad) + L2_W * w0

            gw = np.zeros_like(w)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], grad)
            gw = gw / B + L2_W * w

            gV = np.zeros_like(V)
            for f in range(K):
                sum_f = np.sum(vals_cache[:, :, f], axis=0)
                for j in range(d):
                    vj = xb[:, j]
                    val_j = vals_cache[j, :, f]
                    term = grad * (sum_f - val_j) / B
                    np.add.at(gV[j, :, f], vj, term)
            gV += L2_V * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int j = 0; j < d; j++) {
            score += w[(long)j * 256 + xi[j]];
        }
        for (int f = 0; f < K; f++) {
            float sum_f = 0.0f;
            float sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = V[((long)j * 256 + xi[j]) * K + f];
                sum_f += val;
                sum_sq += val * val;
            }
            score += 0.5f * (sum_f * sum_f - sum_sq);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```