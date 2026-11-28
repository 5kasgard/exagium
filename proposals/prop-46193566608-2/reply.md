```hypothesis
Family: label-hashed-ngram — linear model on unigram + hashed bigram features (per-feature embeddings).
Why: Character-level next-char prediction is dominated by local n-gram statistics (e.g., "th", "he", "in"). Adding 15 hashed bigram features (2048 buckets each) captures these interactions with minimal collisions, while remaining a pure lookup-sum at inference (31 vector adds of length 65). Should exceed label-linear's 33.75% at similar cost (~2× weights, ~2× adds).
Failure signal: If dev accuracy ≤ 0.3375, either hash collisions destroy the bigram signal or the Adam/L2 schedule needs tuning on the 20% tuning split.
```

```python
import json, math, struct, sys

import numpy as np

BIGRAM_BUCKETS = 2048
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 10
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    assert d == 16 and C == 65

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Embeddings: unigram [d,256,C], bigram [d-1,BIGRAM_BUCKETS,C], bias [C]
    unigram_emb = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    bigram_emb = rng.normal(0, 0.01, size=(d - 1, BIGRAM_BUCKETS, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_uni, v_uni = np.zeros_like(unigram_emb), np.zeros_like(unigram_emb)
    m_bi, v_bi = np.zeros_like(bigram_emb), np.zeros_like(bigram_emb)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)

            logits = np.zeros((bs, C), dtype=np.float32)
            logits += bias

            for p in range(d):
                logits += unigram_emb[p, X[idx, p]]
            for p in range(d - 1):
                h = (X[idx, p].astype(np.uint32) * 256 + X[idx, p + 1].astype(np.uint32)) % BIGRAM_BUCKETS
                logits += bigram_emb[p, h]

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y[idx]] -= 1.0
            grad = probs / bs

            g_uni = np.zeros_like(unigram_emb)
            for p in range(d):
                np.add.at(g_uni[p], X[idx, p], grad)

            g_bi = np.zeros_like(bigram_emb)
            for p in range(d - 1):
                h = (X[idx, p].astype(np.uint32) * 256 + X[idx, p + 1].astype(np.uint32)) % BIGRAM_BUCKETS
                np.add.at(g_bi[p], h, grad)

            g_bias = grad.sum(axis=0)

            t += 1
            # Unigram Adam
            m_uni = BETA1 * m_uni + (1 - BETA1) * (g_uni + L2 * unigram_emb)
            v_uni = BETA2 * v_uni + (1 - BETA2) * (g_uni * g_uni)
            unigram_emb -= LR * (m_uni / (1 - BETA1 ** t)) / (np.sqrt(v_uni / (1 - BETA2 ** t)) + EPS)

            # Bigram Adam
            m_bi = BETA1 * m_bi + (1 - BETA1) * (g_bi + L2 * bigram_emb)
            v_bi = BETA2 * v_bi + (1 - BETA2) * (g_bi * g_bi)
            bigram_emb -= LR * (m_bi / (1 - BETA1 ** t)) / (np.sqrt(v_bi / (1 - BETA2 ** t)) + EPS)

            # Bias Adam
            m_bias = BETA1 * m_bias + (1 - BETA1) * g_bias
            v_bias = BETA2 * v_bias + (1 - BETA2) * (g_bias * g_bias)
            bias -= LR * (m_bias / (1 - BETA1 ** t)) / (np.sqrt(v_bias / (1 - BETA2 ** t)) + EPS)

    # Write weights: magic, version, d, BIGRAM_BUCKETS, C, then arrays (little-endian float32)
    magic, version = 0x484E474C, 1
    out = struct.pack("<5i", magic, version, d, BIGRAM_BUCKETS, C)
    out += unigram_emb.astype("<f4").tobytes()
    out += bigram_emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x484E474C || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], BIGRAM_BUCKETS = hd[3], C = hd[4];
    if (d != 16 || C != 65 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * C + (long)(d - 1) * BIGRAM_BUCKETS * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *unigram_emb = (const float *)(hd + 5);
    const float *bigram_emb = unigram_emb + (long)d * 256 * C;
    const float *bias = bigram_emb + (long)(d - 1) * BIGRAM_BUCKETS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];

        for (int p = 0; p < d; p++) {
            const float *emb = unigram_emb + ((long)p * 256 + xi[p]) * C;
            for (int c = 0; c < C; c++) logits[c] += emb[c];
        }
        for (int p = 0; p < d - 1; p++) {
            uint32_t h = (xi[p] * 256 + xi[p + 1]) % BIGRAM_BUCKETS;
            const float *emb = bigram_emb + ((long)p * BIGRAM_BUCKETS + h) * C;
            for (int c = 0; c < C; c++) logits[c] += emb[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```