```hypothesis
Factorization Machine (label-fm) with 8-dim embeddings for pairwise interactions. The Adult dataset has strong feature interactions (e.g., education×occupation, capital-gain×hours) that linear models miss. A low-rank FM captures these with O(d*k) parameters and fast inference (91 pairs * 8 = 728 multiply-adds). If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds 2× label-linear, the model does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 20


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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (b, d)
            yi = y[idx]          # (b,)
            b = xi.shape[0]

            # Linear part: w0 + sum_j w[j, xi[:,j]]
            lin = w0 + np.sum(w[np.arange(d), xi.T], axis=0)  # (b,)

            # Pairwise interactions: sum_{j<l} <V[j, xi_j], V[l, xi_l]>
            # Efficient: (sum V)^2 - sum V^2 all / 2
            V_xi = V[np.arange(d), xi.T]       # (d, b, K)
            sum_V = V_xi.sum(axis=0)           # (b, K)
            sum_V2 = (V_xi * V_xi).sum(axis=0) # (b, K)
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))  # (b,)

            logit = lin + inter
            p = sigmoid(logit)
            grad = (p - yi).astype(np.float32)   # (b,)

            # Gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for j in range(d):
                vals = xi[:, j]
                np.add.at(g_w[j], vals, grad)
                # V gradient: for each feature j, grad_V[j, val] += grad * (sum_V - V_xi[j])
                other = sum_V - V_xi[j]          # (b, K)
                for k in range(K):
                    np.add.at(g_V[j, :, k], vals, grad * other[:, k])

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V

            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)

            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights.bin
    # magic(0x464D0001), d, K, C, w0, w[d][256], V[d][256][K] all float32 little-endian
    out = struct.pack("<4i f", 0x464D0001, d, K, C, w0)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D0001) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int K = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 16);
    float w0 = *ptr++;
    const float *w = ptr; ptr += (size_t)d * 256;
    const float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[8], sum_V2[8], V_xi[14][8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Load V[feature][value] into V_xi
        for (int j = 0; j < d; j++) {
            const float *src = V + ((size_t)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) V_xi[j][f] = src[f];
        }

        // Linear part
        float logit = w0;
        for (int j = 0; j < d; j++) logit += w[j * 256 + xi[j]];

        // Pairwise: 0.5 * ((sum V)^2 - sum V^2)
        for (int f = 0; f < K; f++) {
            sum_V[f] = 0.0f;
            sum_V2[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V_xi[j][f];
                sum_V[f] += v;
                sum_V2[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_V[f] * sum_V[f] - sum_V2[f];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```