```hypothesis
Factorization Machine (FM) with tiny embeddings (k=4) captures pairwise feature interactions
while staying extremely fast: O(d·k) per item. On Adult's 14 mixed columns this should beat
linear's 0.8524 dev accuracy (GBDT reaches 0.8664) at near-linear inference cost (~1k Ir/item).
Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```

```python
"""Factorization Machine for tabular label tasks: 14-byte items -> 2 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x464D5F31, d, k, C, w0, w[d][256], v[d][256][k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    y_pm = 2 * y - 1  # -1 / +1

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y_pm[idx]
            B = Xb.shape[0]

            # Forward
            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0)  # (B,)
            S = np.zeros((B, K), dtype=np.float32)
            sum_sq = np.zeros(B, dtype=np.float32)
            for j in range(d):
                v_j = v[j, Xb[:, j]]          # (B, K)
                S += v_j
                sum_sq += np.sum(v_j * v_j, axis=1)
            inter = 0.5 * (np.sum(S * S, axis=1) - sum_sq)
            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = p - (yb + 1) / 2  # dL/dlogit = p - y (y in {0,1})

            # Backward
            g_w0 = np.sum(grad_logit)
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)

            for j in range(d):
                vals = Xb[:, j]
                np.add.at(g_w[j], vals, grad_logit)
                # v gradient: grad_logit[:,None] * (S - v[j,vals])
                term = grad_logit[:, None] * (S - v[j, vals])
                np.add.at(g_v[j], vals, term)

            # L2
            g_w += L2 * w
            g_v += L2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * g_w0
            v_w0 = 0.999 * v_w0 + 0.001 * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (math.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # v
            m_v = 0.9 * m_v + 0.1 * g_v
            v_v = 0.999 * v_v + 0.001 * g_v * g_v
            v -= LR * (m_v / (1 - 0.9 ** t)) / (np.sqrt(v_v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    magic = 0x464D5F31  # "FM_1"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || K > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int u = 0; u < K; u++) S[u] = 0.0f;
        float sum_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            logit += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * K;
            for (int u = 0; u < K; u++) {
                float vju = vj[u];
                S[u] += vju;
                sum_sq += vju * vju;
            }
        }
        float dotS = 0.0f;
        for (int u = 0; u < K; u++) dotS += S[u] * S[u];
        logit += 0.5f * (dotS - sum_sq);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```