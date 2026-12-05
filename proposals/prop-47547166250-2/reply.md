```hypothesis
Family: label-fm (factorization machine with per-field embeddings). Adult has 14 mixed-type fields; FM captures pairwise interactions via the sum-of-squares trick, adding only O(d·k) inference work. With k=8 we expect dev accuracy >0.86 (beating label-linear's 0.8524) at ~150 ns/item. If dev accuracy ≤0.8524 or ns/item >300 the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x464D4C31, int32 d, C, k; float32 L[d][256][C], b[C], V[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    L = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.normal(0, 0.01, (d, 256, C, K))).astype(np.float32)
    params = [L, b, V]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                lin += L[j, xb[:, j], :]

            inter = np.zeros((B, C), np.float32)
            sum_f = np.zeros((B, C, K), np.float32)
            for c in range(C):
                for j in range(d):
                    sum_f[:, c, :] += V[j, xb[:, j], c, :]
                inter[:, c] = 0.5 * np.sum(sum_f[:, c, :] ** 2, axis=1)
                for j in range(d):
                    inter[:, c] -= 0.5 * np.sum(V[j, xb[:, j], c, :] ** 2, axis=1)

            scores = lin + inter + b

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dscores = (probs / B).astype(np.float32)

            # Gradients
            db = dscores.sum(axis=0)

            dL = np.zeros_like(L)
            for j in range(d):
                for c in range(C):
                    np.add.at(dL[j, :, c], xb[:, j], dscores[:, c])

            dV = np.zeros_like(V)
            for c in range(C):
                for j in range(d):
                    v = xb[:, j]
                    Vj = V[j, v, c, :]
                    grad_factor = dscores[:, c][:, None] * (sum_f[:, c, :] - Vj)
                    for f in range(K):
                        np.add.at(dV[j, :, c, f], v, grad_factor[:, f])

            # L2 regularization
            dL += L2 * L
            dV += L2 * V

            grads = [dL, db, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, C, K)
    body = L.astype("<f4").tobytes() + b.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index. */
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
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *b = L + (long)d * 256 * C;
    const float *V = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * C * K);
    float *sum_f_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Lj = L + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += Lj[c];
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                sum_f[c * K + f] = 0.0f;
                sum_f_sq[c * K + f] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *Vj = V + (((long)j * 256 + v) * C + c) * K;
                for (int f = 0; f < K; f++) {
                    float val = Vj[f];
                    sum_f[c * K + f] += val;
                    sum_f_sq[c * K + f] += val * val;
                }
            }
            for (int f = 0; f < K; f++) {
                float sf = sum_f[c * K + f];
                scores[c] += 0.5f * (sf * sf - sum_f_sq[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```