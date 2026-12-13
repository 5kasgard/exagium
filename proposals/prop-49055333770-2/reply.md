```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, crucial for tabular data like Adult (e.g., education×occupation, marital-status×relationship). With k=8 factors, the model adds only ~256KB weights and ~700 ops/item, staying near label-linear's speed while modeling interactions linear models miss. If dev accuracy doesn't exceed label-linear's 0.8524, the interactions aren't sufficiently learnable with this capacity/optimization.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with k=8 latent factors, shared
per-class embeddings, per-class linear weights. Adam lr=0.01, L2=1e-4,
minibatch 64, epochs min(100, ceil(600000/n)). Exported as lookup tables:
magic 0x464D3101, d, k, C; float32 bias[C], linear[C][d][256], embed[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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

    # params: bias[C], linear[C,d,256], embed[C,d,256,K]
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    params = [bias, linear, embed]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # forward
            S = np.zeros((m, C, K), np.float32)  # sum_f
            Q = np.zeros((m, C, K), np.float32)  # sum_sq_f
            scores = bias[None, :] + np.sum(linear[:, xb.T, np.arange(d)], axis=2).T  # (m,C)
            for c in range(C):
                for f in range(K):
                    vals = embed[c, np.arange(d), xb.T, f]  # (d,m)
                    S[:, c, f] = vals.sum(axis=0)
                    Q[:, c, f] = (vals * vals).sum(axis=0)
                scores[:, c] += 0.5 * np.sum(S[:, c] * S[:, c] - Q[:, c], axis=1)

            # softmax + grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grads = probs / m  # (m,C) dL/dscore

            # backward
            dbias = grads.sum(axis=0).astype(np.float32)
            dlinear = np.zeros_like(linear)
            dembed = np.zeros_like(embed)

            for c in range(C):
                g = grads[:, c]  # (m,)
                # linear grad: for each feature j, value v, add g[i] where xb[i,j]==v
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(dlinear[c, j], vals, g)
                # embed grad: dembed[c,j,v,f] += g[i] * (S[i,c,f] - embed[c,j,v,f]) where xb[i,j]==v
                for f in range(K):
                    for j in range(d):
                        vals = xb[:, j]
                        # S[:,c,f] is (m,), embed[c,j,vals,f] is (m,)
                        diff = S[:, c, f] - embed[c, j, vals, f]
                        np.add.at(dembed[c, j, :, f], vals, g * diff)

            grads_list = [dbias, dlinear, dembed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads_list)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, k, C, bias, linear, embed
    magic = 0x464D3101
    expected = 16 + 4 * (C + C * d * 256 + C * d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: magic 0x464D3101, d, k, C; float32 bias[C], linear[C][d][256], embed[C][d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * C * K);
    float *Q = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) { S[c * K + f] = 0.0f; Q[c * K + f] = 0.0f; }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += linear[((long)c * d + j) * 256 + v];
                const float *e = embed + ((long)c * d * 256 + j * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    S[c * K + f] += val;
                    Q[c * K + f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float sf = S[c * K + f];
                scores[c] += 0.5f * (sf * sf - Q[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```