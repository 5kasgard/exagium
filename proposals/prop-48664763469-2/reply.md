```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has 8 categorical fields where pairwise interactions (e.g., education × occupation) are predictive. A rank-8 FM captures these via low-rank embeddings, adding only ~1000 parameters over linear. Inference is O(d·K) table lookups (d=14, K=8), far cheaper than MLP/GBDT. If dev accuracy ≤ 0.8524 (label-linear), the interaction hypothesis fails or rank is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    enc = []
    feature_idx = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(("ordinal", (mu, sd), [feature_idx]))
            feature_idx += 1
        else:
            vals = np.unique(X[:, j])
            mapping = {}
            f_indices = []
            for val in vals:
                mapping[int(val)] = feature_idx
                f_indices.append(feature_idx)
                feature_idx += 1
            enc.append(("categorical", mapping, f_indices))
    D = feature_idx

    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        t, params, f_indices = enc[j]
        if t == "ordinal":
            mu, sd = params
            f = f_indices[0]
            Z[:, f] = (X[:, j].astype(np.float32) - mu) / sd
        else:
            mapping = params
            for val, f in mapping.items():
                Z[X[:, j] == val, f] = 1.0

    w0 = np.float32(0.0)
    w = np.zeros(D, dtype=np.float32)
    V = rng.normal(0, 0.01, (D, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            B = len(yy)

            linear = w0 + z @ w
            zV = z @ V
            z2 = z * z
            V2 = V * V
            zV2 = z2 @ V2
            interaction = 0.5 * np.sum(zV * zV - zV2, axis=1)
            score = linear + interaction

            p = 1.0 / (1.0 + np.exp(-score))
            grad_score = (p - yy) / B

            grad_w0 = np.sum(grad_score)
            grad_w = z.T @ grad_score + L2 * w

            g_zV = grad_score[:, None] * zV
            term1 = z.T @ g_zV
            sum_g_z2 = z2.T @ grad_score
            term2 = V * sum_g_z2[:, None]
            grad_V = term1 - term2 + L2 * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    linear_table = np.zeros((d, 256), dtype=np.float32)
    V_table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        t, params, f_indices = enc[j]
        if t == "ordinal":
            mu, sd = params
            f = f_indices[0]
            for v in range(256):
                val = (v - mu) / sd
                linear_table[j, v] = w[f] * val
                V_table[j, v, :] = V[f, :] * val
        else:
            mapping = params
            for v in range(256):
                if v in mapping:
                    f = mapping[v]
                    linear_table[j, v] = w[f]
                    V_table[j, v, :] = V[f, :]

    out = struct.pack("<4i", 0x464D31, d, K, 2)
    out += struct.pack("<f", w0)
    out += linear_table.astype("<f4").tobytes()
    out += V_table.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    float *linear_table = ptr;
    ptr += d * 256;
    float *V_table = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vk = calloc(K, sizeof(float));
    float *sum_vk2 = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < K; kk++) {
            sum_vk[kk] = 0.0f;
            sum_vk2[kk] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += linear_table[j * 256 + v];
            float *V_row = V_table + (j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = V_row[kk];
                sum_vk[kk] += val;
                sum_vk2[kk] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_vk[kk] * sum_vk[kk] - sum_vk2[kk];
        }
        interaction *= 0.5f;

        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_vk);
    free(sum_vk2);
    return 0;
}
```