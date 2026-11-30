```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank embeddings (k=4), crucial for tabular data like Adult where feature crosses (e.g., education × occupation) boost accuracy. Adds only ~14k params and ~100 ops/item vs label-linear's ~7k params, so should exceed 0.8524 dev accuracy at ~800 Ir/item. Fails if interactions don't help or optimization diverges (shows ≤0.8524 or >1200 Ir/item).
```
```python
"""Factorization Machine (degree-2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-byte linear weights + k-dim embeddings. Magic 0x464D31, d, k, C; float32 linear[d][256][C], embed[d][256][k], bias[C].
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(300000/n)), seed=1."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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

    # params: linear[d,256,C], embed[d,256,K], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_scores = np.zeros((bsz, C), np.float32)
            emb_sum = np.zeros((bsz, K), np.float32)
            emb_sq_sum = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                lin_scores += linear[j, v]
                e = embed[j, v]
                emb_sum += e
                emb_sq_sum += e * e
            fm = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1, keepdims=True)
            scores = lin_scores + fm + bias

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            d_scores = (probs / bsz).astype(np.float32)

            # gradients
            grad_linear = np.zeros_like(linear)
            grad_embed = np.zeros_like(embed)
            grad_bias = d_scores.sum(axis=0)

            d_fm = d_scores.sum(axis=1)  # (bsz,)
            for j in range(d):
                v = xb[:, j]
                np.add.at(grad_linear[j], v, d_scores)
                e_jv = embed[j, v]
                grad_e = (emb_sum - e_jv) * d_fm[:, None]
                np.add.at(grad_embed[j], v, grad_e)

            # L2 regularization
            grad_linear += L2 * linear
            grad_embed += L2 * embed

            grads = [grad_linear, grad_embed, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, k, C, linear, embed, bias
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256 * C;
    const float *bias = embed + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int m = 0; m < K; m++) emb_sum[m] = emb_sq_sum[m] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_jv = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_jv[c];
            const float *emb_jv = embed + ((long)j * 256 + v) * K;
            for (int m = 0; m < K; m++) {
                float e = emb_jv[m];
                emb_sum[m] += e;
                emb_sq_sum[m] += e * e;
            }
        }

        float fm = 0.0f;
        for (int m = 0; m < K; m++) fm += emb_sum[m] * emb_sum[m] - emb_sq_sum[m];
        fm *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += fm;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```