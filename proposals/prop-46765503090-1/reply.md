```hypothesis
Family: label-ngram2 (linear model on positional unigrams and bigrams).
Why: The task is next-character prediction with 16-byte context. A linear model on unigrams (label-linear) ignores local character interactions. Adding bigram features for each adjacent pair captures n-gram statistics without explosion (65^2=4225 per position, 15 positions). The model remains a single linear layer, so inference is fast (31 vector adds per item). Training uses the same Adam/L2 recipe as label-linear but on a larger sparse feature space.
Failure signal: If dev accuracy does not exceed 0.34 (label-linear's 0.3375), bigrams add no useful signal or overfit despite L2.
```

```python
"""label-ngram2: linear model on positional unigrams and bigrams for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x4E475232, d, C, num_features; int32 unigram_map[d*256], bigram_map[(d-1)*256*256]; float32 W[num_features, C]."""
import json, math, struct, sys

import numpy as np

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Build feature maps: unigrams (d positions) and bigrams (d-1 positions)
    unigram_map = -np.ones((d, 256), dtype=np.int32)
    bigram_map = -np.ones((d - 1, 256, 256), dtype=np.int32)
    feat_idx = 0
    for j in range(d):
        vals = np.unique(X[:, j])
        for v in vals:
            unigram_map[j, v] = feat_idx
            feat_idx += 1
    for j in range(d - 1):
        pairs = np.unique(X[:, j:j+2], axis=0)
        for b1, b2 in pairs:
            bigram_map[j, b1, b2] = feat_idx
            feat_idx += 1
    num_features = feat_idx

    # Prepare sparse feature indices for each example
    feat_indices = []
    for i in range(n):
        idxs = []
        for j in range(d):
            u = unigram_map[j, X[i, j]]
            if u >= 0:
                idxs.append(u)
        for j in range(d - 1):
            b = bigram_map[j, X[i, j], X[i, j+1]]
            if b >= 0:
                idxs.append(b)
        feat_indices.append(np.array(idxs, dtype=np.int32))

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (num_features, C)) * math.sqrt(6.0 / num_features)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)
            # forward
            scores = np.zeros((batch_size, C), dtype=np.float32)
            for b, i in enumerate(idx):
                for f in feat_indices[i]:
                    scores[b] += W[f]
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # gradient
            probs[np.arange(batch_size), y[idx]] -= 1.0
            probs /= batch_size
            # accumulate gradient per feature
            grad = np.zeros_like(W)
            for b, i in enumerate(idx):
                for f in feat_indices[i]:
                    grad[f] += probs[b]
            # L2
            grad += L2 * W
            # Adam update
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x4E475232  # 'NGR2'
    header = struct.pack("<4i", magic, d, C, num_features)
    unigram_bytes = unigram_map.astype("<i4").tobytes()
    bigram_bytes = bigram_map.astype("<i4").tobytes()
    weight_bytes = W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + unigram_bytes + bigram_bytes + weight_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-ngram2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x4E475232), d, C, num_features (int32),
 *   unigram_map[d*256] (int32), bigram_map[(d-1)*256*256] (int32),
 *   W[num_features*C] (float32). */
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
    if (nw < 16 || hd[0] != 0x4E475232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], num_features = hd[3];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 16L + 4L * (d * 256 + (d - 1) * 256 * 256 + (long)num_features * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    int32_t *unigram_map = hd + 4;
    int32_t *bigram_map = unigram_map + d * 256;
    const float *W = (const float *)(bigram_map + (d - 1) * 256 * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, sizeof(float) * C);
        for (int j = 0; j < d; j++) {
            int32_t idx = unigram_map[j * 256 + xi[j]];
            if (idx >= 0) {
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        for (int j = 0; j < d - 1; j++) {
            int32_t idx = bigram_map[j * 256 * 256 + xi[j] * 256 + xi[j + 1]];
            if (idx >= 0) {
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```