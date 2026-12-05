```hypothesis
Family: label-fm (Factorization Machine with shared pairwise interactions).
Why: Adult has mixed categorical/ordinal features where pairwise interactions (e.g., education×occupation, marital×sex) are predictive. FM models all pairwise interactions with O(d*k) parameters and O(d*k) inference using the sum-trick, avoiding the O(d^2) cost. With k=4 it should exceed label-linear's 0.8524 accuracy while staying under ~2000 Ir/item.
Failure: If dev accuracy ≤0.8524 or Ir/item ≥3000, the model doesn't justify its complexity over label-linear or label-mlp16.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Model: score[c] = w0[c] + sum_j w[c,j,x_j] + 0.5*(||sum_j v_j||^2 - sum_j ||v_j||^2)
where v_j = V[j, x_j] in R^k. Shared interactions across classes.
Exported: magic 0x464D3130, d, k, C; float32 w0[C], w[C,d,256], V[d,256,k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    for j, t in enumerate(card["input"]["types"]):
        if t == "categorical":
            V[j, 255, :] = 0.0
            w[:, j, 255] = 0.0

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            scores = w0[None, :] + np.sum(w[:, np.arange(d), xb.T], axis=1).T
            V_gathered = V[np.arange(d)[:, None], xb.T]
            sum_v = np.sum(V_gathered, axis=0)
            sum_sq = np.sum(V_gathered * V_gathered, axis=(0, 2))
            dot_sum = np.sum(sum_v * sum_v, axis=1)
            interaction = 0.5 * (dot_sum - sum_sq)
            scores += interaction[:, None]

            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            gw0 = np.sum(grad_scores, axis=0) + L2 * w0

            gw = np.zeros_like(w)
            for j in range(d):
                for c in range(C):
                    gw[c, j] += np.bincount(xb[:, j], weights=grad_scores[:, c], minlength=256)
            gw += L2 * w

            g_inter = np.sum(grad_scores, axis=1)
            gV = np.zeros_like(V)
            for j in range(d):
                v_j = V_gathered[j]
                diff = sum_v - v_j
                weighted_diff = g_inter[:, None] * diff
                for k_idx in range(K):
                    gV[j, :, k_idx] += np.bincount(xb[:, j], weights=weighted_diff[:, k_idx], minlength=256)
            gV += L2 * V

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            for j, typ in enumerate(card["input"]["types"]):
                if typ == "categorical":
                    V[j, 255, :] = 0.0
                    w[:, j, 255] = 0.0

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0-255). Output: 1 byte class index.
 * Weights format: magic 0x464D3130, int32 d, K, C; float32 w0[C], w[C][d][256], V[d][256][K].
 * Interaction: 0.5*(||sum v_j||^2 - sum ||v_j||^2) shared across classes. */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * C * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[256];
        for (int c = 0; c < C; c++) scores[c] = w0[c];

        float sum_v[64] = {0};
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += w[((long)c * d + j) * 256 + v];
            }
            const float *v_ptr = V + ((long)j * 256 + v) * K;
            for (int k_idx = 0; k_idx < K; k_idx++) {
                float val = v_ptr[k_idx];
                sum_v[k_idx] += val;
                sum_sq += val * val;
            }
        }
        float dot_sum = 0.0f;
        for (int k_idx = 0; k_idx < K; k_idx++) dot_sum += sum_v[k_idx] * sum_v[k_idx];
        float interaction = 0.5f * (dot_sum - sum_sq);
        for (int c = 0; c < C; c++) scores[c] += interaction;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```