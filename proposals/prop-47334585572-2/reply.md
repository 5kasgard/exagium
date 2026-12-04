```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). 
Why: Adult has strong feature interactions (e.g., education×occupation, marital×sex) that linear models miss. FM captures all pairwise interactions via low-rank embeddings (k=4 per class) with O(d·k·C) inference cost, adding minimal overhead vs label-linear. 
Failure: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000.
```
```python
"""Factorization Machine for tabular label tasks: per-feature-value embeddings per class.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of d bytes is a categorical value 0..255. Model: score_c = bias_c + Σ_j linear[j,val,c] + ½ Σ_f (Σ_j v_{j,val,f,c})² - Σ_j v_{j,val,f,c}².
Adam lr 1e-2, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)). Seed 1.
Weights: magic 0x464D3130, int32 d,k,C; float32 linear[d*256*C], embed[d*256*k*C], bias[C]."""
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
    rng = np.random.default_rng(SEED)

    # params: linear[d,256,C], embed[d,256,K,C], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # forward
            scores = np.tile(bias, (m, 1))  # [m, C]
            sum_v = np.zeros((m, K, C), np.float32)
            sum_v2 = np.zeros((m, K, C), np.float32)

            for j in range(d):
                vals = xb[:, j]
                scores += linear[j, vals]  # [m, C]
                ev = embed[j, vals]        # [m, K, C]
                sum_v += ev
                sum_v2 += ev * ev

            fm = 0.5 * (sum_v * sum_v - sum_v2).sum(axis=1)  # [m, C]
            scores += fm

            # softmax + cross-entropy grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = (probs / m).astype(np.float32)   # [m, C]

            # backward
            grad_linear = np.zeros_like(linear)
            grad_embed = np.zeros_like(embed)
            grad_bias = grad_scores.sum(axis=0)

            # fm gradient w.r.t sum_v: grad_fm = sum_v * grad_scores[:,:,None]  [m,K,C]
            grad_fm = sum_v * grad_scores[:, :, None]     # [m, K, C]
            # grad w.r.t embed: grad_fm - (v * grad_scores[:,:,None]) summed over samples per (j,val)
            # Actually: d(fm)/d(v) = sum_v - v, so grad_embed += (grad_fm - v * grad_scores) per sample
            for j in range(d):
                vals = xb[:, j]
                # linear grad
                np.add.at(grad_linear[j], vals, grad_scores)
                # embed grad
                ev = embed[j, vals]                       # [m, K, C]
                g_emb = grad_fm - ev * grad_scores[:, :, None]
                np.add.at(grad_embed[j], vals, g_emb)

            # L2
            grad_linear += L2 * linear
            grad_embed += L2 * embed

            # Adam update
            t += 1
            grads = [grad_linear, grad_embed, grad_bias]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C, linear, embed, bias
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t lin_sz = (size_t)d * 256 * C;
    size_t emb_sz = (size_t)d * 256 * K * C;
    size_t bias_sz = C;
    long expected = 16 + 4L * (lin_sz + emb_sz + bias_sz);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + lin_sz;
    const float *bias = embed + emb_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K * C);
    float *sum_v2 = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        memset(sum_v, 0, sizeof(float) * K * C);
        memset(sum_v2, 0, sizeof(float) * K * C);

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const float *lin_ptr = linear + ((size_t)j * 256 + val) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_ptr[c];

            const float *emb_ptr = embed + (((size_t)j * 256 + val) * K * C);
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < K; f++) {
                    float v = emb_ptr[f * C + c];
                    sum_v[f * C + c] += v;
                    sum_v2[f * C + c] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[f * C + c];
                fm += 0.5f * (sv * sv - sum_v2[f * C + c]);
            }
            scores[c] += fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```