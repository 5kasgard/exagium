```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset benefits from pairwise feature interactions (e.g., education×occupation, marital-status×relationship). A factorization machine captures all pairwise interactions via low-rank factorized embeddings, adding only O(d·k) parameters and inference cost (k=8), which is faster than an MLP hidden layer while modeling non-linearity. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: linear weights + factorized pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes each byte as categorical (256 values) with
per-value linear weight and k-dim embedding. Adam lr=1e-2, L2=1e-4, batch=256, epochs=50.
Exports: int32 magic 0x464D4C31, d, k, C; float32 lin[C][d][256], emb[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-4, 256, 50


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

    # Parameters: linear weights [C, d, 256], embeddings [d, 256, K], bias [C]
    lin = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [lin, emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(idx):
        x = X[idx]  # [B, d]
        B = len(idx)
        # Linear part: [B, C]
        out = bias.copy()
        for c in range(C):
            for j in range(d):
                out[:, c] += lin[c, j, x[:, j]]
        # FM interaction part (shared across classes)
        for f in range(K):
            sum_f = np.zeros(B, np.float32)
            sum_sq_f = np.zeros(B, np.float32)
            for j in range(d):
                v = emb[j, x[:, j], f]
                sum_f += v
                sum_sq_f += v * v
            inter = 0.5 * (sum_f * sum_f - sum_sq_f)
            for c in range(C):
                out[:, c] += inter
        return out

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            yy = y[idx]
            logits = forward(idx)
            g = softmax_grad(logits, yy)  # [B, C]

            # Gradients
            glin = np.zeros_like(lin)
            gemb = np.zeros_like(emb)
            gbias = g.sum(axis=0).astype(np.float32)

            # Linear gradients
            for c in range(C):
                gc = g[:, c]
                for j in range(d):
                    np.add.at(glin[c, j], X[idx, j], gc)

            # Embedding gradients
            for f in range(K):
                sum_f = np.zeros(len(idx), np.float32)
                for j in range(d):
                    sum_f += emb[j, X[idx, j], f]
                for j in range(d):
                    v = emb[j, X[idx, j], f]
                    # d(inter)/dv = sum_f - v
                    gv = (sum_f - v) * g.sum(axis=1)  # [B]
                    np.add.at(gemb[j, :, f], X[idx, j], gv)

            grads = [glin.astype(np.float32), gemb.astype(np.float32), gbias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Export weights
    # Layout: lin[C][d][256] flattened, then emb[d][256][K] flattened, then bias[C]
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (0-255 each). Output: 1 byte class index (argmax).
 * Weights format: int32 magic 0x464D4C31, d, k, C; float32 lin[C][d][256], emb[d][256][k], bias[C]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)C * d * 256;
    const float *bias = emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base_lin = (long)j * 256;
            long base_emb = ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) {
                scores[c] += lin[(long)c * d * 256 + base_lin + v];
            }
            for (int f = 0; f < K; f++) {
                float ev = emb[base_emb + f];
                sum_f[f] += ev;
                sum_sq_f[f] += ev * ev;
            }
        }

        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
            for (int c = 0; c < C; c++) scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```