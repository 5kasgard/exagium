```hypothesis
Family: label-fm (2nd-order Factorization Machine).
Why: Adult income has strong pairwise interactions (education×occupation, marital-status×relationship, capital-gain×hours-per-week). FM models all feature interactions via low-rank embeddings (k=4), adding ~36k params over linear. With d=14, inference computes 91 dot products of size 4 per item — negligible overhead.
Failure: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```
```python
"""Factorization Machine (2nd order) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D4C31, d, k, C; float32 bias, W[d][256], E[d][256][k]."""
import json, math, struct, sys
import numpy as np

K = 4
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
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            linear = np.zeros(B, np.float32)
            for j in range(d):
                linear += W[j, xb[:, j]]

            inter = np.zeros(B, np.float32)
            for i in range(d):
                ei = E[i, xb[:, i]]
                for j in range(i+1, d):
                    ej = E[j, xb[:, j]]
                    inter += np.sum(ei * ej, axis=1)

            logits = bias + linear + inter
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yb).astype(np.float32)

            g_bias = np.mean(grad)
            g_W = np.zeros_like(W)
            g_E = np.zeros_like(E)

            for b in range(B):
                g = grad[b]
                xbb = xb[b]
                for j in range(d):
                    g_W[j, xbb[j]] += g
                sum_emb = np.zeros(K, np.float32)
                for j in range(d):
                    sum_emb += E[j, xbb[j]]
                for j in range(d):
                    g_E[j, xbb[j]] += g * (sum_emb - E[j, xbb[j]])

            g_W = g_W / B + L2 * W
            g_E = g_E / B + L2 * E

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            W -= LR * (m_W / (1 - beta1**t)) / (np.sqrt(v_W / (1 - beta2**t)) + eps)

            m_E = beta1 * m_E + (1 - beta1) * g_E
            v_E = beta2 * v_E + (1 - beta2) * g_E * g_E
            E -= LR * (m_E / (1 - beta1**t)) / (np.sqrt(v_E / (1 - beta2**t)) + eps)

    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (2nd order) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: int32 magic(0x464D4C31), d, k, C; float32 bias, W[d][256], E[d][256][k]. */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *E = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        for (int j = 0; j < d; j++)
            linear += W[(long)j * 256 + xi[j]];

        float inter = 0.0f;
        for (int i = 0; i < d; i++) {
            const float *ei = E + ((long)i * 256 + xi[i]) * K;
            for (int j = i + 1; j < d; j++) {
                const float *ej = E + ((long)j * 256 + xi[j]) * K;
                float dot = 0.0f;
                for (int kk = 0; kk < K; kk++) dot += ei[kk] * ej[kk];
                inter += dot;
            }
        }

        float logit = bias + linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```