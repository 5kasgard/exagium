```hypothesis
Factorization Machine (FM) with rank-8 embeddings captures pairwise feature interactions (e.g., education×occupation, marital-status×relationship) known to be predictive in Adult, while keeping inference at O(d·k·C) ≈ 224 multiply-adds per item. It should beat label-linear's 0.8524 accuracy at similar CPU cost (~1000 Ir/item). Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy. Encodes each column's 256 byte values with a linear weight
and a k-dim embedding per class. Trains with Adam on cross-entropy. Exports: magic 0x464D4C31, d, k, C;
float32 linear[d][256][C], embed[d][256][C][k], bias[C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: linear[d, 256, C], embed[d, 256, C, K], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, C, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Linear logits: [bsz, C]
            logits = bias + np.sum(linear[np.arange(d)[:, None], xb.T, :], axis=0).T  # [bsz, C]

            # FM logits: 0.5 * sum_c [ (sum_j v_{j,x_j,c})^2 - sum_j v_{j,x_j,c}^2 ]
            # embed[j, xb, c, k] -> [d, bsz, C, K]
            e = embed[np.arange(d)[:, None], xb.T, :, :]  # [d, bsz, C, K]
            sum_e = e.sum(axis=0)          # [bsz, C, K]
            sum_e2 = (e * e).sum(axis=0)   # [bsz, C, K]
            fm = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=2))  # [bsz, C]
            logits += fm

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # [bsz, C]

            # Gradients
            # linear grad: sum_i grad_logits[i, c] * 1_{x_j = v}
            grad_linear = np.zeros_like(linear)
            for j in range(d):
                for c in range(C):
                    np.add.at(grad_linear[j, :, c], xb[:, j], grad_logits[:, c])

            # embed grad: for each j, c, k: sum_i grad_logits[i, c] * (sum_{j'} e_{j',x_{j'},c,k} - e_{j,x_j,c,k})
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                # sum_e is [bsz, C, K], e[:, j] is [bsz, C, K]
                diff = sum_e - e[j]  # [bsz, C, K]
                for c in range(C):
                    for k in range(K):
                        np.add.at(grad_embed[j, :, c, k], xb[:, j], grad_logits[:, c] * diff[:, c, k])

            grad_bias = grad_logits.sum(axis=0)

            # L2 regularization
            grad_linear += L2 * linear
            grad_embed += L2 * embed
            # no L2 on bias

            grads = [grad_linear, grad_embed, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, linear, embed, bias
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || d > 256 || K < 1 || K > 64 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256 * C;
    const float *bias = embed + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = malloc(sizeof(float) * C * K);
    float *sum_e2 = malloc(sizeof(float) * C * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *lj = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += lj[c];
        }

        // FM part
        memset(sum_e, 0, sizeof(float) * C * K);
        memset(sum_e2, 0, sizeof(float) * C * K);
        for (int j = 0; j < d; j++) {
            const float *ej = embed + ((long)j * 256 + xi[j]) * C * K;
            for (int c = 0; c < C; c++) {
                const float *ejc = ej + c * K;
                float *se = sum_e + c * K;
                float *se2 = sum_e2 + c * K;
                for (int kk = 0; kk < K; kk++) {
                    float v = ejc[kk];
                    se[kk] += v;
                    se2[kk] += v * v;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float *se = sum_e + c * K;
            float *se2 = sum_e2 + c * K;
            float fm = 0.0f;
            for (int kk = 0; kk < K; kk++) fm += se[kk] * se[kk] - se2[kk];
            logits[c] += 0.5f * fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```