```hypothesis
label-ngramlin: Linear model on direct unigram features (all 16 positions) plus hashed bigram/trigram features from the 3 most recent positions. Character prediction relies heavily on local n-gram context; adding 2 bigrams + 1 trigram captures sequential dependencies that independent unigrams miss. Expects to beat label-linear (33.75%) with ~2x inference cost. If dev accuracy <= 34.0%, the hashed n-gram features add insufficient signal.
```

```python
import json, struct, sys

import numpy as np

HASH_SIZE = 4096
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
BIGRAM_POS = [(13, 14), (14, 15)]
TRIGRAM_POS = [(13, 14, 15)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_feature(vals, seed=0x9e3779b9):
    h = seed
    for v in vals:
        h = (h * 1315423911) ^ v
        h = (h ^ (h >> 16)) * 0x45d9f3b
        h = (h ^ (h >> 16)) * 0x45d9f3b
        h ^= h >> 16
    return h & 0xffffffff


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    W_uni = np.zeros((d, 256, C), dtype=np.float32)
    W_ng = np.zeros((HASH_SIZE, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)

    m_uni, v_uni = np.zeros_like(W_uni), np.zeros_like(W_uni)
    m_ng, v_ng = np.zeros_like(W_ng), np.zeros_like(W_ng)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    t = 0
    max_epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            logits = np.zeros((B, C), dtype=np.float32)
            for j in range(d):
                logits += W_uni[j, xb[:, j], :]

            for p1, p2 in BIGRAM_POS:
                for i in range(B):
                    h = hash_feature((p1, p2, xb[i, p1], xb[i, p2])) % HASH_SIZE
                    logits[i] += W_ng[h]

            for p1, p2, p3 in TRIGRAM_POS:
                for i in range(B):
                    h = hash_feature((p1, p2, p3, xb[i, p1], xb[i, p2], xb[i, p3])) % HASH_SIZE
                    logits[i] += W_ng[h]

            logits += b

            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            g = (probs / B).astype(np.float32)

            grad_uni = np.zeros_like(W_uni)
            for j in range(d):
                np.add.at(grad_uni[j], xb[:, j], g)
            grad_uni += L2 * W_uni

            grad_ng = np.zeros_like(W_ng)
            for p1, p2 in BIGRAM_POS:
                for i in range(B):
                    h = hash_feature((p1, p2, xb[i, p1], xb[i, p2])) % HASH_SIZE
                    grad_ng[h] += g[i]
            for p1, p2, p3 in TRIGRAM_POS:
                for i in range(B):
                    h = hash_feature((p1, p2, p3, xb[i, p1], xb[i, p2], xb[i, p3])) % HASH_SIZE
                    grad_ng[h] += g[i]
            grad_ng += L2 * W_ng

            grad_b = g.sum(axis=0)

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(W_uni, grad_uni, m_uni, v_uni),
                                       (W_ng, grad_ng, m_ng, v_ng),
                                       (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x4E47524C
    out = struct.pack("<6i", magic, d, HASH_SIZE, C, len(BIGRAM_POS), len(TRIGRAM_POS))
    out += W_uni.astype("<f4").tobytes()
    out += W_ng.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    for p1, p2 in BIGRAM_POS:
        out += struct.pack("<2B", p1, p2)
    for p1, p2, p3 in TRIGRAM_POS:
        out += struct.pack("<3B", p1, p2, p3)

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

static uint32_t hash_feature(const uint8_t *vals, int nvals) {
    uint32_t h = 0x9e3779b9;
    for (int i = 0; i < nvals; i++) {
        h = h * 1315423911u ^ vals[i];
        h = (h ^ (h >> 16)) * 0x45d9f3bu;
        h = (h ^ (h >> 16)) * 0x45d9f3bu;
        h ^= h >> 16;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E47524C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    int HASH_SIZE = hd[2];
    int C = hd[3];
    int n_bigram = hd[4];
    int n_trigram = hd[5];

    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *W_uni = (float *)(hd + 6);
    float *W_ng = W_uni + (long)d * 256 * C;
    float *b = W_ng + (long)HASH_SIZE * C;
    uint8_t *pos_bytes = (uint8_t *)(b + C);

    uint8_t bigram_pos[10][2];
    uint8_t trigram_pos[10][3];
    uint8_t *p = pos_bytes;
    for (int i = 0; i < n_bigram; i++) {
        bigram_pos[i][0] = p[0]; bigram_pos[i][1] = p[1]; p += 2;
    }
    for (int i = 0; i < n_trigram; i++) {
        trigram_pos[i][0] = p[0]; trigram_pos[i][1] = p[1]; trigram_pos[i][2] = p[2]; p += 3;
    }

    long expected = 24 + (long)d * 256 * C * 4 + (long)HASH_SIZE * C * 4 + C * 4 + n_bigram * 2 + n_trigram * 3;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, b, C * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *w = W_uni + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        for (int bi = 0; bi < n_bigram; bi++) {
            int p1 = bigram_pos[bi][0], p2 = bigram_pos[bi][1];
            uint8_t vals[4] = {p1, p2, xi[p1], xi[p2]};
            uint32_t h = hash_feature(vals, 4) % HASH_SIZE;
            const float *w = W_ng + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        for (int ti = 0; ti < n_trigram; ti++) {
            int p1 = trigram_pos[ti][0], p2 = trigram_pos[ti][1], p3 = trigram_pos[ti][2];
            uint8_t vals[6] = {p1, p2, p3, xi[p1], xi[p2], xi[p3]};
            uint32_t h = hash_feature(vals, 6) % HASH_SIZE;
            const float *w = W_ng + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```