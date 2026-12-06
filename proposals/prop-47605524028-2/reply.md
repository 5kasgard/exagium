```hypothesis
Family: label-fm (Factorization Machine, rank K=8).
Why: Adult has 14 features with strong pairwise interactions (education×occupation, marital×relationship, etc.). FM models all pairwise interactions via low-rank factor vectors (O(d·K) params), adding expressive power over linear with minimal inference overhead (one extra O(d·K) pass).
Failure: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 2× label-linear (~1500 Ir/item).
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format: int32 magic=0x464D5F31, d, K, C; float32 w0, W[d][256], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.02
L2 = 1e-4
BATCH = 256
EPOCHS = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = X_bytes.shape[0]

    # Parameters
    w0 = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yb = y[idx]
            bsz = len(yb)

            # Forward
            linear = w0 + np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            sum_V = np.sum(V[np.arange(d)[:, None], xb.T], axis=0)        # (bsz, K)
            sum_V2 = np.sum(V[np.arange(d)[:, None], xb.T] ** 2, axis=0)  # (bsz, K)
            fm = 0.5 * np.sum(sum_V ** 2 - sum_V2, axis=1)
            logits = linear + fm
            p = sigmoid(logits)

            # Gradients
            grad = (p - yb).astype(np.float32)  # (bsz,)
            # w0
            gw0 = grad.mean()
            # W: (d, 256)
            gW = np.zeros_like(W)
            np.add.at(gW, (np.arange(d)[:, None], xb.T), grad / bsz)
            gW += L2 * W
            # V: (d, 256, K)
            gV = np.zeros_like(V)
            # For each sample, each feature, each k: grad * (sum_V[sample,k] - V[feat,val,k])
            for i in range(bsz):
                xi = xb[i]
                sv = sum_V[i]  # (K,)
                for j in range(d):
                    v = V[j, xi[j]]  # (K,)
                    gV[j, xi[j]] += grad[i] * (sv - v)
            gV /= bsz
            gV += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Pack weights
    magic = 0x464D5F31  # "FM_1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        memset(sumV, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear += W[(size_t)j * 256 + v];
            const float *Vjv = V + ((size_t)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) sumV[kk] += Vjv[kk];
        }
        float fm = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sumV[kk];
            fm += s * s;
            // subtract sum of squares
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                float val = V[((size_t)j * 256 + v) * K + kk];
                fm -= val * val;
            }
        }
        fm *= 0.5f;
        float score = linear + fm;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```