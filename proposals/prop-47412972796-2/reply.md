```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: Adult has strong feature interactions (e.g., education×occupation, capital-gain×hours-per-week). FM captures all pairwise interactions via low-rank embeddings (K=8) with O(dK) inference cost, much cheaper than MLP or GBDT. Beats linear (0.852) by modeling interactions; matches or beats MLP16 (0.859) with lower latency.
Failure signal: Dev accuracy ≤ 0.852 (no better than linear) or inference > 2000 Ir/item.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 1e-4, 256, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    factor = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_fac = np.zeros_like(factor)
    v_fac = np.zeros_like(factor)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx].astype(np.float32)
            B = len(idx)

            lin_scores = w0 + np.sum(linear[np.arange(d), x.T], axis=0)

            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v_j = factor[j, x[:, j]]
                sum_v += v_j
                sum_v2 += v_j * v_j
            fm_scores = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            scores = lin_scores + fm_scores
            p = 1.0 / (1.0 + np.exp(-scores))
            grad_scores = (p - yy).astype(np.float32)

            grad_w0 = np.mean(grad_scores)

            grad_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_linear[j], x[:, j], grad_scores)
            grad_linear /= B

            grad_factor = np.zeros_like(factor)
            for j in range(d):
                vals = x[:, j]
                v_j = factor[j, vals]
                coeff = (sum_v - v_j) * grad_scores[:, None]
                for k in range(K):
                    np.add.at(grad_factor[j, :, k], vals, coeff[:, k])
                grad_factor[j] /= B

            grad_linear += L2 * linear
            grad_factor += L2_FM * factor
            grad_w0 += L2 * w0

            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * grad_w0
            v_w0 = 0.999 * v_w0 + 0.001 * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)

            m_lin = 0.9 * m_lin + 0.1 * grad_linear
            v_lin = 0.999 * v_lin + 0.001 * grad_linear * grad_linear
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)

            m_fac = 0.9 * m_fac + 0.1 * grad_factor
            v_fac = 0.999 * v_fac + 0.001 * grad_factor * grad_factor
            factor -= LR * (m_fac / (1 - 0.9 ** t)) / (np.sqrt(v_fac / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x464D0001, d, K, card["classes"])
    out += struct.pack("<f", w0)
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K < 1 || K > 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    float *linear = ptr; ptr += (size_t)d * 256;
    float *factor = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int j = 0; j < d; j++) score += linear[j * 256 + xi[j]];

        for (int k_idx = 0; k_idx < K; k_idx++) { sum_v[k_idx] = 0.0f; sum_v2[k_idx] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = factor + ((size_t)j * 256 + xi[j]) * K;
            for (int k_idx = 0; k_idx < K; k_idx++) {
                float val = v[k_idx];
                sum_v[k_idx] += val;
                sum_v2[k_idx] += val * val;
            }
        }
        float fm = 0.0f;
        for (int k_idx = 0; k_idx < K; k_idx++) fm += sum_v[k_idx] * sum_v[k_idx] - sum_v2[k_idx];
        score += 0.5f * fm;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```