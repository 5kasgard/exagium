```hypothesis
Family: label-fm (Factorization Machine). Adult has strong feature interactions (education×occupation, marital-status×sex, hours-per-week×age) that linear models miss. A FM with k=4 factors adds only ~14×4=56 multiply-adds per record over linear (719 Ir/item → ~1100), capturing pairwise interactions via factorized vectors. It should reach ~0.858 accuracy. If dev accuracy ≤0.853 or Ir/item ≥2000, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes each of d=14 input bytes as 256-value categorical.
Learns bias, linear weights w[d][256], and factor vectors V[d][256][k] (k=4). Logistic loss, Adam lr=3e-3, L2=1e-4,
batch=64, epochs=min(100, ceil(600000/n)). Exports: int32 magic 0x464D3100, d, k, C; float32 bias, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    assert C == 2
    rng = np.random.default_rng(SEED)

    # Parameters: bias, w[d][256], V[d][256][K]
    bias = np.float32(0.0)
    w = (rng.normal(0, 0.01, (d, 256)) * 0).astype(np.float32)  # zero init for linear
    V = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y[idx]           # (B,)
            B = len(yb)

            # Linear term: bias + sum_j w[j, xb[:,j]]
            linear = bias + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)

            # Interaction term: 0.5 * ( (sum_j V[j, xb[:,j]])^2 - sum_j V[j, xb[:,j]]^2 )
            # V_j = V[np.arange(d), xb.T]  # (d, B, K)
            V_j = V[np.arange(d), xb.T]   # (d, B, K)
            sum_V = np.sum(V_j, axis=0)   # (B, K)
            sum_V2 = np.sum(V_j * V_j, axis=0)  # (B, K)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)  # (B,)

            logits = linear + inter
            probs = sigmoid(logits)
            grad = (probs - yb).astype(np.float32)  # (B,)

            # Gradients
            g_bias = np.mean(grad)

            # g_w[j, v] = mean_{i: xb[i,j]=v} grad[i] + L2 * w[j,v]
            g_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)
            g_w /= B
            g_w += L2 * w

            # g_V[j, v, k] = mean_{i: xb[i,j]=v} grad[i] * (sum_V[i,k] - V[j,v,k]) + L2 * V[j,v,k]
            g_V = np.zeros_like(V)
            for j in range(d):
                xj = xb[:, j]  # (B,)
                V_jv = V[j, xj]  # (B, K)
                # grad[:,None] * (sum_V - V_jv)  -> (B, K)
                contrib = grad[:, None] * (sum_V - V_jv)
                for v in range(256):
                    mask = (xj == v)
                    if np.any(mask):
                        g_V[j, v] = contrib[mask].mean(axis=0)
            g_V += L2 * V

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat_V = m_V / (1 - beta1 ** t)
            v_hat_V = v_V / (1 - beta2 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + eps)

    # Pack weights: magic, d, K, C; bias; w[d][256]; V[d][256][K]
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (0 or 1).
 * Weights: int32 magic=0x464D3100, d, K, C; float32 bias, w[d][256], V[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K < 1 || K > 16 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1L + d * 256L + d * 256L * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;                           // 1
    const float *w = p; p += d * 256;            // d*256
    const float *V = p;                          // d*256*K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int u = 0; u < K; u++) sum_V[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w[j * 256 + v];
            const float *Vjv = V + (j * 256 + v) * K;
            for (int u = 0; u < K; u++) sum_V[u] += Vjv[u];
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_V[u] * sum_V[u];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vjv = V + (j * 256 + v) * K;
            for (int u = 0; u < K; u++) inter -= Vjv[u] * Vjv[u];
        }
        inter *= 0.5f;

        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```