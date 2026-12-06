```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). The Adult dataset has known strong pairwise interactions (e.g., education × occupation, marital-status × relationship) that a linear model cannot capture. A degree-2 FM with low-rank (K=8) per-class embeddings adds only ~57K parameters and ~200 multiply-adds per item, staying well below label-mlp16's cost while modeling all feature crosses. If dev accuracy does not exceed label-linear's 0.8524, the approach fails to justify its extra complexity.
```
```python
"""Factorization Machine (degree 2) with per-class embeddings for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 T[d][256][C], bias[C], E[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters
    T = np.zeros((d, 256, C), np.float32)          # linear weights
    bias = np.zeros(C, np.float32)                  # bias
    E = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)  # embeddings

    # Adam state
    params = [T, bias, E]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            linear = bias + np.sum(T[np.arange(d), xb.T, :], axis=0)  # (bsz, C)
            scores = linear.copy()
            sum_e = np.zeros((C, bsz, K), np.float32)
            sum_e2 = np.zeros((C, bsz, K), np.float32)
            for c in range(C):
                for j in range(d):
                    e = E[c, j, xb[:, j], :]          # (bsz, K)
                    sum_e[c] += e
                    sum_e2[c] += e * e
            fm = 0.5 * np.sum(sum_e * sum_e - sum_e2, axis=2).T  # (bsz, C)
            scores += fm

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)  # (bsz, C)

            # Gradients
            grad_T = np.zeros_like(T)
            grad_bias = np.zeros_like(bias)
            grad_E = np.zeros_like(E)

            # Linear part
            grad_bias += grad_scores.sum(axis=0)
            for j in range(d):
                # accumulate grad_scores[:, c] into grad_T[j, xb[:, j], c]
                for c in range(C):
                    np.add.at(grad_T[j, :, c], xb[:, j], grad_scores[:, c])

            # FM part
            for c in range(C):
                g = grad_scores[:, c]  # (bsz,)
                for j in range(d):
                    e = E[c, j, xb[:, j], :]  # (bsz, K)
                    # d(fm)/de = sum_e - e
                    diff = (sum_e[c] - e) * g[:, None]  # (bsz, K)
                    np.add.at(grad_E[c, j, :, :], xb[:, j], diff)

            # L2 regularization on all parameters
            grad_T += L2 * T
            grad_bias += L2 * bias
            grad_E += L2 * E

            grads = [grad_T, grad_bias, grad_E]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; T, bias, E
    header = struct.pack("<4i", 0x464D4C31, d, K, C)
    out = header + T.astype("<f4").tobytes() + bias.astype("<f4").tobytes() + E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) with per-class embeddings for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: the argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)d * 256 * C;
    const float *E = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_e = malloc(sizeof(float) * C * K);
    float *sum_e2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int j = 0; j < d; j++) {
                scores[c] += T[((long)j * 256 + xi[j]) * C + c];
            }
            for (int kk = 0; kk < K; kk++) {
                sum_e[c * K + kk] = 0.0f;
                sum_e2[c * K + kk] = 0.0f;
            }
        }

        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                const float *e = E + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_e[c * K + kk] += val;
                    sum_e2[c * K + kk] += val * val;
                }
            }
            float fm = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float se = sum_e[c * K + kk];
                fm += se * se - sum_e2[c * K + kk];
            }
            scores[c] += 0.5f * fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```