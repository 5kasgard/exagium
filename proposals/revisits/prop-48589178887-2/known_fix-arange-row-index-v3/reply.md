```hypothesis
Factorization Machine (FM) with low-rank embeddings captures pairwise feature interactions crucial for tabular data like Adult. It extends the linear model with a second-order term computed in O(d·k) time per item (k=4). Expect to beat label-linear (0.8524) while staying faster than label-mlp16. If dev accuracy ≤ 0.8524 or latency ≥ label-mlp16, the hypothesis fails.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 20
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0)  # (bsz,)
            sum_V = np.zeros((bsz, K), dtype=np.float32)
            sum_sq_V = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                v = Xb[:, j]
                V_j = V[j, v]          # (bsz, K)
                sum_V += V_j
                sum_sq_V += V_j * V_j
            interaction = 0.5 * np.sum(sum_V * sum_V - sum_sq_V, axis=1)
            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            p = np.clip(p, 1e-12, 1 - 1e-12)
            grad_score = p - yb        # (bsz,)

            # Gradients
            dw0 = np.mean(grad_score).astype(np.float32)
            dw = np.zeros_like(w)
            dV = np.zeros_like(V)
            for j in range(d):
                v = Xb[:, j]
                for val in range(256):
                    mask = (v == val)
                    if not np.any(mask):
                        continue
                    g = grad_score[mask]
                    dw[j, val] = np.mean(g)
                    for f in range(K):
                        dV[j, val, f] = np.mean(g * (sum_V[mask, f] - V[j, val, f]))

            # L2 regularization
            dw += L2 * w
            dV += L2 * V

            # Adam updates
            t += 1
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * dw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * dw0 * dw0
            m_hat = m_w0 / (1 - BETA1 ** t)
            v_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # w
            m_w = BETA1 * m_w + (1 - BETA1) * dw
            v_w = BETA2 * v_w + (1 - BETA2) * dw * dw
            m_hat = m_w / (1 - BETA1 ** t)
            v_hat = v_w / (1 - BETA2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # V
            m_V = BETA1 * m_V + (1 - BETA1) * dV
            v_V = BETA2 * v_V + (1 - BETA2) * dV * dV
            m_hat = m_V / (1 - BETA1 ** t)
            v_hat = v_V / (1 - BETA2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x464D3130  # "FM10"
    out = bytearray()
    out += struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || k > 16 || d <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = *ptr++;
    const float *w = ptr; ptr += d * 256;
    const float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = (float *)malloc(k * sizeof(float));
    float *sum_sq_V = (float *)malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0;
        for (int f = 0; f < k; f++) { sum_V[f] = 0.0f; sum_sq_V[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += w[j * 256 + v];
            const float *V_jv = V + (j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = V_jv[f];
                sum_V[f] += val;
                sum_sq_V[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_V[f] * sum_V[f] - sum_sq_V[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V); free(sum_sq_V);
    return 0;
}
```