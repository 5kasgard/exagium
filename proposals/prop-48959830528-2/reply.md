```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed ordinal/categorical features where pairwise interactions (e.g., education × occupation, capital-gain × hours) are known to matter. A rank-8 FM captures these via low-rank dot products, adding only ~57k parameters over linear. Inference uses the O(d·K) FM trick (sum-v squared minus sum-v-squared), so cost stays near label-linear. If dev accuracy ≤ 0.8524 or Ir/item > 1000, the model fails its goal.
```

```python
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2_LIN, L2_FAC, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 1e-4, 256, 600000, 50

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
    d, C = card["input"]["bytes"], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    Linear = np.zeros((d, 256, C), dtype=np.float32)
    Factor = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    m_L, v_L = np.zeros_like(Linear), np.zeros_like(Linear)
    m_F, v_F = np.zeros_like(Factor), np.zeros_like(Factor)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                lin += Linear[j, xb[:, j], :]

            fac = np.zeros((B, C), np.float32)
            for c in range(C):
                sv = np.zeros((B, K), np.float32)
                ss = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = Factor[j, xb[:, j], :, c]
                    sv += v; ss += v * v
                fac[:, c] = 0.5 * np.sum(sv * sv - ss, axis=1)

            scores = lin + fac + bias
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            g = probs / B

            gL = np.zeros_like(Linear)
            for j in range(d):
                for c in range(C):
                    np.add.at(gL[j, :, c], xb[:, j], g[:, c])
            gL += L2_LIN * Linear

            gF = np.zeros_like(Factor)
            for c in range(C):
                sv = np.zeros((B, K), np.float32)
                for j in range(d):
                    sv += Factor[j, xb[:, j], :, c]
                gc = g[:, c]
                for j in range(d):
                    v = Factor[j, xb[:, j], :, c]
                    gv = gc[:, None] * (sv - v)
                    for f in range(K):
                        np.add.at(gF[j, :, f, c], xb[:, j], gv[:, f])
            gF += L2_FAC * Factor

            gb = g.sum(axis=0)

            t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(Linear, gL, m_L, v_L), (Factor, gF, m_F, v_F), (bias, gb, m_b, v_b)]:
                m *= b1; m += (1 - b1) * grad
                v *= b2; v += (1 - b2) * grad * grad
                mh = m / (1 - b1 ** t)
                vh = v / (1 - b2 ** t)
                param -= LR * mh / (np.sqrt(vh) + eps)

    out = struct.pack("<4i", 0x464D3132, d, K, C)
    out += Linear.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += Factor.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Linear = (const float *)(hd + 4);
    const float *bias = Linear + (long)d * 256 * C;
    const float *Factor = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            const float *w = Linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_sq[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = Factor + (((long)j * 256 + xi[j]) * K) * C + c;
                for (int f = 0; f < K; f++) {
                    float vf = v[f * C];
                    sum_v[f] += vf;
                    sum_sq[f] += vf * vf;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_sq[f];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores); free(sum_v); free(sum_sq);
    return 0;
}
```