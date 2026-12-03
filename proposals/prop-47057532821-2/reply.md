```hypothesis
Family: label-fm (Factorization Machine for tabular classification).
Why: Adult income has strong feature interactions (education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via low-rank factorization (k=8), adding only ~57K params over linear baseline. Per-byte lookup tables make inference fast: O(C*d*k + C*d^2*k) ≈ 1500 FLOPs/item.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 1500 (2× label-linear).
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-class linear weights W[c][j][v] and latent vectors V[c][j][v][f] for each column j, value v, factor f.
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(100, ceil(600000/n)). Seed=1.
Exports: magic 0x464D464D, d, k, C; float32 W[C][d][256], V[C][d][256][k], b[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 100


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

    W = np.zeros((C, d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = np.zeros((B, C), dtype=np.float32)
            for c in range(C):
                for j in range(d):
                    scores[:, c] += W[c, j, xb[:, j]]
                for i in range(d):
                    for j in range(i + 1, d):
                        vi = V[c, i, xb[:, i]]
                        vj = V[c, j, xb[:, j]]
                        scores[:, c] += np.sum(vi * vj, axis=1)
                scores[:, c] += b[c]

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs.astype(np.float32)
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            grad_b = np.zeros_like(b)

            for c in range(C):
                g = grad_scores[:, c]
                grad_b[c] = np.sum(g)
                for j in range(d):
                    np.add.at(grad_W[c, j], xb[:, j], g)
                for i in range(d):
                    for j in range(i + 1, d):
                        vi = V[c, i, xb[:, i]]
                        vj = V[c, j, xb[:, j]]
                        g_exp = g[:, None]
                        np.add.at(grad_V[c, i], xb[:, i], vj * g_exp)
                        np.add.at(grad_V[c, j], xb[:, j], vi * g_exp)

            grad_W += L2 * W
            grad_V += L2 * V

            t += 1
            grads = [grad_W, grad_V, grad_b]
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D464D, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D464D, d, k, C; float32 W[C][d][256], V[C][d][256][k], b[C]. */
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
    if (nw < 16 || hd[0] != 0x464D464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 * (1 + k) + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)C * d * 256;
    const float *b = V + (long)C * d * 256 * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int c = 0; c < C; c++) {
            float score = b[c];
            for (int j = 0; j < d; j++) {
                score += W[((long)c * d + j) * 256 + xi[j]];
            }
            for (int i1 = 0; i1 < d; i1++) {
                const float *vi = V + ((long)c * d + i1) * 256 * k + (long)xi[i1] * k;
                for (int i2 = i1 + 1; i2 < d; i2++) {
                    const float *vj = V + ((long)c * d + i2) * 256 * k + (long)xi[i2] * k;
                    float dot = 0.0f;
                    for (int f = 0; f < k; f++) dot += vi[f] * vj[f];
                    score += dot;
                }
            }
            scores[c] = score;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```