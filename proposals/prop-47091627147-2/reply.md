```hypothesis
Family: label-fm (Factorization Machine with rank-4 embeddings).
Why: Adult has strong categorical interactions (e.g., education×occupation); FM captures all pairwise interactions in O(d·k) time, improving over linear while staying faster than MLP/GBDT.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 719 Ir/item, the model does not meet its goal.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C, bias, W[d*256], V[d*256*k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    assert C == 2, "only binary supported"

    rng = np.random.default_rng(SEED)
    # parameters
    b = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mb, mW, mV = np.float32(0.0), np.zeros_like(W), np.zeros_like(V)
    vb, vW, vV = np.float32(0.0), np.zeros_like(W), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # forward
            linear = b + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            V_sum = np.zeros((B, K), dtype=np.float32)
            V_sq_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j], :]
                V_sum += v
                V_sq_sum += v * v
            interaction = 0.5 * np.sum(V_sum * V_sum - V_sq_sum, axis=1)
            logits = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # (B,)

            # gradients
            db = np.mean(grad_logit)
            dW = np.zeros_like(W)
            for j in range(d):
                np.add.at(dW[j], xb[:, j], grad_logit)
            dW /= B
            dW += 2 * L2 * W

            dV = np.zeros_like(V)
            for j in range(d):
                v_j = V[j, xb[:, j], :]  # (B, K)
                dv = grad_logit[:, np.newaxis] * (V_sum - v_j)  # (B, K)
                for f in range(K):
                    np.add.at(dV[j, :, f], xb[:, j], dv[:, f])
            dV /= B
            dV += 2 * L2 * V

            # Adam update
            t += 1
            # bias
            mb = BETA1 * mb + (1 - BETA1) * db
            vb = BETA2 * vb + (1 - BETA2) * db * db
            m_bc = mb / (1 - BETA1 ** t)
            v_bc = vb / (1 - BETA2 ** t)
            b -= LR * m_bc / (np.sqrt(v_bc) + EPS)

            # W
            mW = BETA1 * mW + (1 - BETA1) * dW
            vW = BETA2 * vW + (1 - BETA2) * dW * dW
            mW_bc = mW / (1 - BETA1 ** t)
            vW_bc = vW / (1 - BETA2 ** t)
            W -= LR * mW_bc / (np.sqrt(vW_bc) + EPS)

            # V
            mV = BETA1 * mV + (1 - BETA1) * dV
            vV = BETA2 * vV + (1 - BETA2) * dV * dV
            mV_bc = mV / (1 - BETA1 ** t)
            vV_bc = vV / (1 - BETA2 ** t)
            V -= LR * mV_bc / (np.sqrt(vV_bc) + EPS)

    # write weights.bin
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<I", magic)
    out += struct.pack("<3i", d, K, C)
    out += struct.pack("<f", b)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *b = (float *)(hd + 4);
    float *W = b + 1;
    float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = *b;
        float V_sum[16], V_sq_sum[16];  /* K <= 16 in practice */
        for (int f = 0; f < K; f++) { V_sum[f] = 0.0f; V_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            logit += W[(long)j * 256 + val];
            float *v = V + ((long)j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                V_sum[f] += vf;
                V_sq_sum[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (V_sum[f] * V_sum[f] - V_sq_sum[f]);
        }
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```