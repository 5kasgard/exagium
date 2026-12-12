```hypothesis
A per-class Factorization Machine (FM) with rank-4 latent vectors learns pairwise field interactions at near-linear inference cost. Adult's predictive signal relies on field interactions (education×occupation, marital-status×relationship) which linear models miss. The FM treats all 256 quantile bins per field as categorical, shares no parameters across classes, and is trained with Adam on cross-entropy. If dev accuracy ≤ 0.853 or Ir/item ≥ 1500, the hypothesis fails.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Each field (byte) has 256 values. Per-class: bias, linear weights [d][256], latent vectors [d][256][k].
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)). Rank k=4.
Weights: magic 0x464D31, d, k, C; float32 b[C], w[C][d][256], v[C][d][256][k] (row-major)."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: b[C], w[C, d, 256], v[C, d, 256, K]
    b = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    v = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)

    # Adam state
    mb, mw, mv = np.zeros_like(b), np.zeros_like(w), np.zeros_like(v)
    vb, vw, vv = np.zeros_like(b), np.zeros_like(w), np.zeros_like(v)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            scores = np.tile(b, (bs, 1))  # [bs, C]
            for c in range(C):
                for j in range(d):
                    scores[:, c] += w[c, j, xb[:, j]]
            for c in range(C):
                sum_v = np.zeros((bs, K), np.float32)
                sum_v2 = np.zeros((bs, K), np.float32)
                for j in range(d):
                    vj = v[c, j, xb[:, j]]
                    sum_v += vj
                    sum_v2 += vj * vj
                scores[:, c] += 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grads = probs / bs  # [bs, C]

            # Backward
            gb = grads.sum(axis=0)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for c in range(C):
                for j in range(d):
                    np.add.at(gw[c, j], xb[:, j], grads[:, c])
                sum_v = np.zeros((bs, K), np.float32)
                for j in range(d):
                    sum_v += v[c, j, xb[:, j]]
                for j in range(d):
                    vj = v[c, j, xb[:, j]]
                    np.add.at(gv[c, j], xb[:, j], (sum_v - vj) * grads[:, c:c+1])

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for param, grad, m, adam_v in [(b, gb, mb, vb), (w, gw, mw, vw), (v, gv, mv, vv)]:
                m *= beta1; m += (1 - beta1) * grad
                adam_v *= beta2; adam_v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = adam_v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += b.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax over C classes).
 * Weights: magic 0x464D31, int32 d, K, C; float32 b[C], w[C][d][256], v[C][d][256][K]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *b = (const float *)(hd + 4);
    const float *w = b + C;
    const float *v = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int j = 0; j < d; j++) {
                scores[c] += w[((long)c * d + j) * 256 + xi[j]];
            }
            for (int f = 0; f < K; f++) {
                sum_v[f] = 0.0f;
                sum_v2[f] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                const float *vj = v + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float vf = vj[f];
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
            }
            for (int f = 0; f < K; f++) {
                scores[c] += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```