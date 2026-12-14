```hypothesis
Factorization Machine (label-fm) with shared factors across classes: learns pairwise feature interactions via low-rank embeddings (k=8) on the raw 14-byte binned features. Well-suited for Adult's mixed ordinal/categorical columns where interactions (e.g., education×occupation) matter. Inference is ~14*(2+8)=140 FMA ops/item – comparable to label-linear (719 Ir/item) but with interaction term. If dev accuracy ≤0.8524 (label-linear), interactions don't help here; if Ir/item ≫1000, implementation is inefficient.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # W_lin[d, 256, C], W_fac[d, 256, K], b_lin[C]
    W_lin = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    W_fac = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # Adam state
    m_lin, v_lin = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_fac, v_fac = np.zeros_like(W_fac), np.zeros_like(W_fac)
    m_b, v_b = np.zeros_like(b_lin), np.zeros_like(b_lin)

    n = X.shape[0]
    steps = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin = b_lin + np.sum(W_lin[xb, np.arange(d)[:, None], :], axis=1)  # [bsz, C]
            v = W_fac[xb, np.arange(d)[:, None], :]  # [bsz, d, K]
            sum_v = v.sum(axis=1)                    # [bsz, K]
            sum_v2 = (v * v).sum(axis=1)             # [bsz, K]
            inter = 0.5 * ((sum_v * sum_v - sum_v2).sum(axis=1, keepdims=True))  # [bsz, 1]
            logits = lin + inter                     # [bsz, C]

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # [bsz, C]

            # gradients
            g_lin = np.zeros_like(W_lin)
            g_fac = np.zeros_like(W_fac)
            g_b = probs.sum(axis=0)

            # linear grads
            for j in range(d):
                g_lin[j, xb[:, j]] += probs  # [bsz, C] -> accumulate

            # factor grads: dI/dv_{j,f} = sum_v_f - v_{j,f}
            dv = sum_v[:, None, :] - v  # [bsz, d, K]
            # chain rule: sum_c probs[:,c] * dv[:,j,f]
            for j in range(d):
                g_fac[j, xb[:, j]] += (probs[:, :, None] * dv[:, j, :]).sum(axis=0)  # [K] per sample -> sum over batch

            # L2
            g_lin += L2 * W_lin
            g_fac += L2 * W_fac
            g_b += L2 * b_lin

            # Adam update
            steps += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (W_lin, g_lin, m_lin, v_lin),
                (W_fac, g_fac, m_fac, v_fac),
                (b_lin, g_b, m_b, v_b),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** steps)
                v_hat = v / (1 - beta2 ** steps)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights: magic, d, K, C; W_lin[d*256*C], W_fac[d*256*K], b_lin[C]
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += W_fac.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *W_fac = W_lin + (long)d * 256 * C;
    const float *b_lin = W_fac + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = W_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_row[c];

            const float *fac_row = W_fac + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float w = fac_row[f];
                sum_v[f] += w;
                sum_v2[f] += w * w;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```