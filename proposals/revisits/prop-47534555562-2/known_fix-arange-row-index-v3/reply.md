```hypothesis
Factorization Machine (FM) with k=8 embeddings per field. Adult has 14 fields (6 ordinal quantile-binned, 8 categorical) with strong pairwise interactions (education×occupation, marital-status×relationship, etc.). FM models all O(d^2) interactions in O(dk) time/params, capturing non-linearities label-linear misses. With ~32K params it trains fast, infers in ~14*8=112 FM muls + 14 linear adds. Should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower latency. Failure: dev accuracy ≤ 0.853.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Each of the d input bytes (0-255) gets a linear weight and a
k-dim embedding. Score = w0 + sum_j L_j[x_j] + 0.5*(||sum_j E_j[x_j]||^2 - sum_j ||E_j[x_j]||^2).
Binary log-loss, Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(500000/n))."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 500000, 50
MAGIC = 0x464D0001  # "FM" version 1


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
    # Parameters: w0, L[d, 256], E[d, 256, K]
    w0 = np.float32(0.0)
    L = np.zeros((d, 256), dtype=np.float32)
    E = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Gather embeddings and linear weights for this batch
            # xb shape (bsz, d), values 0-255
            E_b = E[np.arange(d), xb.T].transpose(1, 0, 2)   # (bsz, d, K)
            L_b = L[np.arange(d), xb.T].T                    # (bsz, d)

            # FM forward
            sum_E = E_b.sum(axis=1)                 # (bsz, K)
            sum_sq_E = (E_b * E_b).sum(axis=1)      # (bsz, K)
            fm = 0.5 * ((sum_E * sum_E).sum(axis=1) - sum_sq_E.sum(axis=1))  # (bsz,)
            lin = L_b.sum(axis=1)                   # (bsz,)
            logit = w0 + lin + fm                   # (bsz,)

            # Binary log-loss gradient: sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)      # (bsz,)

            # Gradients
            g_w0 = grad.mean()
            g_L = np.zeros_like(L)
            g_E = np.zeros_like(E)

            # Linear gradient: for each feature j, add grad to L[j, x_j]
            np.add.at(g_L, (np.arange(d)[:, None], xb[idx].T), grad)

            # FM gradient: d/dE_j[x_j] = grad * (sum_E - E_j[x_j])
            # sum_E_bcast: (bsz, d, K) where each j gets sum_E
            sum_E_bcast = sum_E[:, None, :]         # (bsz, 1, K)
            grad_bcast = grad[:, None, None]        # (bsz, 1, 1)
            g_E_b = grad_bcast * (sum_E_bcast - E_b)  # (bsz, d, K)
            np.add.at(g_E, (np.arange(d)[:, None], xb[idx].T), g_E_b.transpose(1, 0, 2))

            # L2 regularization
            g_L += L2 * L
            g_E += L2 * E

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # L
            m_L = beta1 * m_L + (1 - beta1) * g_L
            v_L = beta2 * v_L + (1 - beta2) * g_L * g_L
            m_hat_L = m_L / (1 - beta1 ** t)
            v_hat_L = v_L / (1 - beta2 ** t)
            L -= LR * m_hat_L / (np.sqrt(v_hat_L) + eps)

            # E
            m_E = beta1 * m_E + (1 - beta1) * g_E
            v_E = beta2 * v_E + (1 - beta2) * g_E * g_E
            m_hat_E = m_E / (1 - beta1 ** t)
            v_hat_E = v_E / (1 - beta2 ** t)
            E -= LR * m_hat_E / (np.sqrt(v_hat_E) + eps)

    # Pack weights: magic, d, K, C, w0, L[d*256], E[d*256*K] all float32 little-endian
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (0-255 each). Output: 1 byte class (0 or 1).
 * Weights: int32 magic, d, K, C; float32 w0, L[d][256], E[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *L = p + 1;                          // [d][256]
    const float *E = p + 1 + (long)d * 256;          // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_E = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        memset(sum_E, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += L[(long)j * 256 + v];
            const float *e = E + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) sum_E[u] += e[u];
        }
        float sum_sq = 0.0f;
        for (int u = 0; u < K; u++) sum_sq += sum_E[u] * sum_E[u];
        float fm = 0.5f * sum_sq;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = E + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) fm -= 0.5f * e[u] * e[u];
        }
        float logit = w0 + lin + fm;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```