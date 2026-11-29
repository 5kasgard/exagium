```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed columns with strong feature interactions (e.g., education×occupation, marital×sex). FM models all pairwise interactions via low-rank embeddings (K=4) at O(d·K) inference cost (~400 ops), beating linear (0.8524) near its speed (719 Ir/item). Failure: dev accuracy ≤0.853 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each of d input bytes (0-255) gets a per-class linear weight and a shared
K-dim embedding. Score_c = b_c + sum_j w_c[j][x_j] + 0.5*sum_f((sum_j e[j][x_j][f])^2 - sum_j e[j][x_j][f]^2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    scale = 0.01
    w = (rng.normal(0, scale, (C, d, 256))).astype(np.float32)
    e = (rng.normal(0, scale, (d, 256, K))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [w, e, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            linear = np.zeros((B, C), np.float32)
            for j in range(d):
                xj = xb[:, j]
                linear += w[:, j, xj].T
            e_gathered = e[np.arange(d), xb.T]
            sum_e = e_gathered.sum(axis=0)
            sum_e2 = (e_gathered * e_gathered).sum(axis=0)
            fm = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=1))
            scores = linear + fm[:, None] + b[None, :]
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B
            grad_b = grad_scores.sum(axis=0)
            grad_w = np.zeros_like(w)
            grad_e = np.zeros_like(e)
            g = grad_scores.sum(axis=1)
            for j in range(d):
                xj = xb[:, j]
                for c in range(C):
                    np.add.at(grad_w[c, j], xj, grad_scores[:, c])
                e_j = e_gathered[j]
                grad_e_j = g[:, None] * (sum_e - e_j)
                np.add.at(grad_e[j], xj, grad_e_j)
            grad_w += L2 * w
            grad_e += L2 * e
            grads = [grad_w, grad_e, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax). */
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
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16 + 4L * ((long)C * d * 256 + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *w = (const float *)(hd + 4);
    const float *e = w + (long)C * d * 256;
    const float *b = e + (long)d * 256 * K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * K);
    float *sum_e2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += w[((long)c * d + j) * 256 + v];
            }
        }
        for (int f = 0; f < K; f++) { sum_e[f] = 0.0f; sum_e2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *ejv = e + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = ejv[f];
                sum_e[f] += val;
                sum_e2[f] += val * val;
            }
        }
        float fm = 0.0f;
        for (int f = 0; f < K; f++) {
            fm += sum_e[f] * sum_e[f] - sum_e2[f];
        }
        fm *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += fm;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```