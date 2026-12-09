```hypothesis
Family: label-fm (Factorization Machine with 8-dimensional embeddings).
Why: Adult data has categorical features with many values; pairwise interactions capture combinatorial effects (e.g., education × occupation) that linear models miss. FMs are fast (O(d*k)) and small (d*256*(1+k) floats). With k=8, model size ~130KB, inference ~2000 instructions/item, expected accuracy ~0.86 (between linear and gbdt).
Failure signal: If dev accuracy ≤ 0.8524 (linear) or instructions/item > 5000, the family does not meet its goal.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20
SEED = 1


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
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    linear = np.zeros((d, 256), dtype=np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            bsz = len(idx)

            lin_sum = np.zeros(bsz, dtype=np.float32)
            for j in range(d):
                lin_sum += linear[j, Xb[:, j]]

            sum_e = np.zeros((bsz, K), dtype=np.float32)
            sum_e_sq = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                e = emb[j, Xb[:, j]]
                sum_e += e
                sum_e_sq += e * e

            interaction = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)
            logits = bias + lin_sum + interaction
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yb).astype(np.float32)

            g_bias = grad.mean()

            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], Xb[:, j], grad)
            g_lin /= bsz

            g_emb = np.zeros_like(emb)
            for j in range(d):
                v = Xb[:, j]
                e = emb[j, v]
                factor = (sum_e - e) * grad[:, None]
                np.add.at(g_emb[j], v, factor)
            g_emb /= bsz

            g_lin += L2 * linear
            g_emb += L2 * emb
            g_bias += L2 * bias

            t += 1
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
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
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;
    const float *bias = emb + (long)d * 256 * K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_e[64], sum_e_sq[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = 0.0f;
        for (int u = 0; u < K; u++) { sum_e[u] = 0.0f; sum_e_sq[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear_sum += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_e[u] += val;
                sum_e_sq[u] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < K; u++) {
            interaction += sum_e[u] * sum_e[u] - sum_e_sq[u];
        }
        interaction *= 0.5f;
        float logit = bias[0] + linear_sum + interaction;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```