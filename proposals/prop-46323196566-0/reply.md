```hypothesis
Family: label-fm (Factorization Machine). Adult income depends strongly on feature interactions (education×occupation, marital-status×relationship, etc.). A factorization machine with k=4 latent dimensions models all pairwise interactions via low-rank dot products, adding only ~14K parameters over linear. Training uses the same Adam/L2 setup as label-linear for determinism. If dev accuracy ≤ 0.8524 (label-linear), the interaction terms do not help or k=4 is insufficient.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 w0[C], w[C][d][256], V[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params per class: w0, w[d][256], V[d][256][K]
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256)) * 0).astype(np.float32)  # zero init for linear
    V = (rng.normal(0, 0.01, (C, d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: compute scores for each class
            # linear part: (C, bsz)
            lin = w0[:, None] + np.sum(w[:, xb.T, np.arange(d)], axis=2).T  # (bsz, C) -> transpose later
            # interaction part
            # V_c_x: (C, bsz, d, K)
            Vcx = V[:, xb.T, np.arange(d)]  # (C, d, bsz, K) -> need (C, bsz, d, K)
            Vcx = Vcx.transpose(0, 2, 1, 3)
            sum_v = Vcx.sum(axis=2)  # (C, bsz, K)
            sum_sq = (sum_v ** 2).sum(axis=2)  # (C, bsz)
            sq_sum = (Vcx ** 2).sum(axis=(2, 3))  # (C, bsz)
            inter = 0.5 * (sum_sq - sq_sum)  # (C, bsz)
            scores = (lin + inter).T  # (bsz, C)

            # softmax and gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)  # (bsz, C)

            # gradients
            # dw0: (C,)
            gw0 = grad_scores.sum(axis=0)  # (C,)
            # dw: (C, d, 256)
            gw = np.zeros_like(w)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(gw[c, j], vals, grad_scores[:, c])
            # dV: (C, d, 256, K)
            gV = np.zeros_like(V)
            # For each class, each sample: dV_{j,val} += grad * (sum_v - v_j)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]  # (bsz,)
                    v_j = Vcx[c, :, j, :]  # (bsz, K)
                    # sum_v for class c: (bsz, K)
                    sv = sum_v[c]  # (bsz, K)
                    # grad for class c: (bsz,)
                    g = grad_scores[:, c, None]  # (bsz, 1)
                    # update: g * (sv - v_j) -> (bsz, K)
                    upd = g * (sv - v_j)
                    np.add.at(gV[c, j], vals, upd)

            # L2 regularization on w and V (not w0)
            gw += L2 * w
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

    # pack weights: magic, d, K, C; then w0[C], w[C*d*256], V[C*d*256*K] all float32 little-endian
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte = argmax class.
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 w0[C], w[C][d][256], V[C][d][256][K]. */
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
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }

    // expected size: 16 + 4*(C + C*d*256 + C*d*256*K)
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)C * d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int kk = 0; kk < K; kk++) sum_v[c * K + kk] = 0.0f;
        }

        // linear + accumulate V vectors
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += w[((long)c * d + j) * 256 + v];
                const float *Vcj = V + ((long)c * d + j) * 256 * K + (long)v * K;
                for (int kk = 0; kk < K; kk++) sum_v[c * K + kk] += Vcj[kk];
            }
        }

        // interaction term
        for (int c = 0; c < C; c++) {
            float sum_sq = 0.0f, sq_sum = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                sum_sq += sv * sv;
            }
            // compute sq_sum by iterating features again (K small, d small)
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *Vcj = V + ((long)c * d + j) * 256 * K + (long)v * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = Vcj[kk];
                    sq_sum += val * val;
                }
            }
            scores[c] += 0.5f * (sum_sq - sq_sum);
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores); free(sum_v);
    return 0;
}
```