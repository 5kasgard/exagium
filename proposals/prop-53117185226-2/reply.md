```hypothesis
Family: label-ffm (Field-aware Factorization Machine). FFMs assign each feature a distinct embedding per interacting field, capturing pairwise interactions more expressively than standard FMs—critical for Adult's mix of categorical (occupation, education, marital-status) and ordinal features where interactions like education×occupation are predictive. With d=14, k=8, inference costs ~1500 ops/item (vs GBT's 7570) while modeling all 91 pairs. If dev accuracy ≤0.8664, field-aware interactions aren't the limiting factor or k=8 is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 50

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

    # params: bias[C], linear[C,d,256], ffm[C,d,d,256,K]
    bias = np.zeros(C, np.float32)
    linear = (rng.normal(0, 0.01, (C, d, 256)) * math.sqrt(2.0 / 256)).astype(np.float32)
    ffm = (rng.normal(0, 0.01, (C, d, d, 256, K)) * math.sqrt(2.0 / 256)).astype(np.float32)
    # zero diagonal (no self-interaction)
    for c in range(C):
        for i in range(d):
            ffm[c, i, i] = 0.0

    params = [bias, linear, ffm]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            scores = bias[None, :].repeat(B, axis=0)  # (B, C)
            for c in range(C):
                for i in range(d):
                    scores[:, c] += linear[c, i, xb[:, i]]
            for c in range(C):
                for i, j in pairs:
                    ei = ffm[c, i, j, xb[:, i], :]   # (B, K)
                    ej = ffm[c, j, i, xb[:, j], :]   # (B, K)
                    scores[:, c] += (ei * ej).sum(axis=1)

            # softmax + grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad = probs / B  # (B, C)

            # gradients
            g_bias = grad.sum(axis=0)
            g_linear = np.zeros_like(linear)
            g_ffm = np.zeros_like(ffm)
            for c in range(C):
                gc = grad[:, c]  # (B,)
                for i in range(d):
                    np.add.at(g_linear[c, i], xb[:, i], gc)
                for i, j in pairs:
                    ei = ffm[c, i, j, xb[:, i], :]   # (B, K)
                    ej = ffm[c, j, i, xb[:, j], :]   # (B, K)
                    gci = gc[:, None] * ej           # (B, K)
                    gcj = gc[:, None] * ei           # (B, K)
                    np.add.at(g_ffm[c, i, j], xb[:, i], gci)
                    np.add.at(g_ffm[c, j, i], xb[:, j], gcj)

            # Adam update with L2
            t += 1
            grads = [g_bias, g_linear, g_ffm]
            for p, gr, (m, v) in zip(params, grads, state):
                gr += L2 * p
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C, bias[C], linear[C,d,256], ffm[C,d,d,256,K]
    magic = 0x314D4646  # 'FFM1'
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += ffm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x314D4646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }

    long expected = 16L + 4L * (C + C * d * 256 + C * d * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *linear = p; p += C * d * 256;
    const float *ffm = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        score[0] = bias[0]; score[1] = bias[1];
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                score[c] += linear[((c * d + j) * 256) + xi[j]];
            }
        }
        for (int c = 0; c < C; c++) {
            const float *ffm_c = ffm + c * d * d * 256 * K;
            for (int i1 = 0; i1 < d; i1++) {
                for (int i2 = i1 + 1; i2 < d; i2++) {
                    const float *e1 = ffm_c + ((i1 * d + i2) * 256 + xi[i1]) * K;
                    const float *e2 = ffm_c + ((i2 * d + i1) * 256 + xi[i2]) * K;
                    float sum = 0.0f;
                    for (int f = 0; f < K; f++) sum += e1[f] * e2[f];
                    score[c] += sum;
                }
            }
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```