```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed-type columns with 256 values each; a low-rank FM captures pairwise feature interactions (crucial for categorical cross-effects like occupation×education) with O(K·d) inference cost (K=8, d=14). It should beat label-linear (0.8524) on accuracy while staying near its latency (≈1k Ir/item vs 719). Failure: dev accuracy ≤0.8524 or Ir/item >2000.
```

```python
"""Factorization Machine for tabular label tasks: linear + low-rank pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x464D31, d, K, C; float32 w0[C], w[d][256][C], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 600000, 100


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
    d, C = card["input"]["bytes"], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, np.float32)
    w = np.zeros((d, 256, C), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward
            linear = np.broadcast_to(w0, (B, C)).copy()
            for j in range(d):
                linear += w[j, xb[:, j], :]

            inter = np.zeros(B, np.float32)
            sum_v = np.zeros((B, K), np.float32)
            for f in range(K):
                for j in range(d):
                    sum_v[:, f] += V[j, xb[:, j], f]
            for f in range(K):
                sv = sum_v[:, f]
                sv2 = np.sum(V[:, xb[:, :], f] ** 2, axis=1)  # WRONG: need per-sample sum of squares
            # Recompute correctly:
            inter.fill(0)
            for f in range(K):
                sv = np.zeros(B, np.float32)
                sv2 = np.zeros(B, np.float32)
                for j in range(d):
                    v = V[j, xb[:, j], f]
                    sv += v
                    sv2 += v * v
                inter += 0.5 * (sv * sv - sv2)

            scores = linear + inter[:, None]
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Backward
            gw0 = grad_scores.sum(axis=0)
            gw = np.zeros_like(w)
            for j in range(d):
                for c in range(C):
                    np.add.at(gw[j, :, c], xb[:, j], grad_scores[:, c])

            gV = np.zeros_like(V)
            grad_inter = grad_scores.sum(axis=1)  # (B,)
            for f in range(K):
                sv = np.zeros(B, np.float32)
                for j in range(d):
                    sv += V[j, xb[:, j], f]
                for j in range(d):
                    v = V[j, xb[:, j], f]
                    gV[j, xb[:, j], f] += (sv - v) * grad_inter

            # Weight decay
            gw += L2 * w
            gV += L2_V * V

            # Adam
            t += 1
            for arr, m, v, grad in [(w0, m_w0, v_w0, gw0),
                                     (w, m_w, v_w, gw),
                                     (V, m_V, v_V, gV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                arr -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)d * 256 * C;
    const float *V = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            const float *wj = w + ((long)j * 256 + val) * C;
            for (int c = 0; c < C; c++) scores[c] += wj[c];
        }
        for (int f = 0; f < K; f++) {
            sum_v[f] = 0.0f; sum_v2[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                int val = xi[j];
                float v = V[((long)j * 256 + val) * K + f];
                sum_v[f] += v;
                sum_v2[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
            for (int c = 0; c < C; c++) scores[c] += inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```