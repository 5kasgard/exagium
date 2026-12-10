```hypothesis
Factorization Machine (FM) with rank-8 latent factors for all 14×256 feature values.
Captures pairwise feature interactions (crucial for tabular data like Adult) while staying
extremely fast: O(d·k) per item (d=14, k=8). Deterministic Adam training on the full
26k rows. Expects to beat label-linear (0.8524) by modeling interactions; if dev accuracy
≤ 0.853 it fails to justify the extra parameters.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic(0x464D3130), d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8                 # FM rank
SEED, LR, L2, L2V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 1e-5, 256, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # FM parameters: w0, w[d,256], V[d,256,k]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: compute scores for both classes (C=2)
            # For binary, we compute one logit; sigmoid for prob
            linear = w0 + np.sum(w[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            # Interaction: 0.5 * sum_k ( (sum_i V[i,xi,k])^2 - sum_i V[i,xi,k]^2 )
            V_x = V[np.arange(d)[:, None], xb.T]          # (d, bsz, k)
            sum_V = V_x.sum(axis=0)                       # (bsz, k)
            sum_V2 = (V_x * V_x).sum(axis=0)              # (bsz, k)
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))  # (bsz,)
            logit = linear + inter                        # (bsz,)

            # Sigmoid + BCE gradient
            p = 1.0 / (1.0 + np.exp(-logit))              # (bsz,)
            grad = (p - yb).astype(np.float32)            # (bsz,)

            # Gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            # Linear weight gradients
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gw[j], vals, grad)
            gw /= bsz
            gw += L2 * w

            # Factor gradients
            # d/dV[i,v,k] = grad * (sum_V[:,k] - V_x[i,:,k])
            for j in range(d):
                vals = xb[:, j]
                V_x_j = V_x[j]                    # (bsz, k)
                # For each sample, factor grad = grad * (sum_V - V_x_j)
                factor_grad = grad[:, None] * (sum_V - V_x_j)  # (bsz, k)
                np.add.at(gV[j], vals, factor_grad)
            gV /= bsz
            gV += L2V * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Export weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Weights: magic(0x464D3130), d, k, C; float32 w0, w[d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float linear = w0;
        for (int j = 0; j < d; j++) linear += w[(long)j * 256 + xi[j]];

        // Interaction part: 0.5 * sum_k (sum_V[k]^2 - sum_V2[k])
        memset(sum_V, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            const float *Vj = V + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) sum_V[kk] += Vj[kk];
        }
        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *Vj = V + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = Vj[kk];
                inter += sum_V[kk] * v - v * v;
            }
        }
        inter *= 0.5f;

        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```