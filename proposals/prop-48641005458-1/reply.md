```hypothesis
We propose "label-ngram-embed": a bag-of-ngrams model (orders 1–5) with learned embeddings via feature hashing. It captures variable-length context statistics like Kneser‑Ney but generalizes across similar n‑grams through distributed representations, potentially exceeding label‑kn’s 0.5157 dev accuracy. If dev accuracy stays below 0.51, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

MAX_ORDER = 5
NUM_BUCKETS = 20000
EMB_DIM = 32
LR = 0.001
L2 = 1e-4
BATCH = 64
EPOCHS = 20
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def hash_ngram(ngram, num_buckets):
    h = 0x811c9dc5
    for b in ngram:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % num_buckets

def main():
    card = json.load(open(sys.argv[1]))
    X = [r for r in records(sys.argv[2])]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N = len(X)
    rng = np.random.default_rng(SEED)

    emb = rng.normal(0, 0.01, (NUM_BUCKETS, EMB_DIM)).astype(np.float32)
    W = rng.normal(0, np.sqrt(2.0/EMB_DIM), (EMB_DIM, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    print("Precomputing n-gram hashes...", file=sys.stderr)
    all_hashes = []
    for x in X:
        hashes = []
        for L in range(1, MAX_ORDER+1):
            for i in range(0, 16 - L + 1):
                hashes.append(hash_ngram(x[i:i+L], NUM_BUCKETS))
        all_hashes.append(np.array(hashes, dtype=np.int32))

    indices = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, N, BATCH):
            idx = indices[start:start+BATCH]
            B = len(idx)
            batch_hashes = np.stack([all_hashes[i] for i in idx])
            emb_batch = emb[batch_hashes]
            feat = emb_batch.sum(axis=1)
            scores = feat @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), y[idx]] -= 1.0
            probs /= B
            grad_W = feat.T @ probs + L2 * W
            grad_b = probs.sum(axis=0)
            grad_feat = probs @ W.T
            grad_emb = np.zeros_like(emb)
            for b_idx in range(B):
                np.add.at(grad_emb, batch_hashes[b_idx], grad_feat[b_idx])
            grad_emb += L2 * emb
            t += 1
            for param, grad, m, v in [(emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1-beta1)*grad
                v *= beta2; v += (1-beta2)*grad*grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x4E47454D
    out = struct.pack("<5i", magic, MAX_ORDER, NUM_BUCKETS, EMB_DIM, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

static uint32_t hash_ngram(const unsigned char *data, int len, uint32_t num_buckets) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h % num_buckets;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E47454D) { fprintf(stderr, "bad weights\n"); return 3; }
    int max_order = hd[1], num_buckets = hd[2], emb_dim = hd[3], C = hd[4];
    if (C < 1 || C > 256 || max_order < 1 || max_order > 16 || num_buckets <= 0 || emb_dim <= 0) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + (long)num_buckets * emb_dim * 4 + (long)emb_dim * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W = emb + (long)num_buckets * emb_dim;
    const float *b = W + (long)emb_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * emb_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int d = 0; d < emb_dim; d++) feat[d] = 0.0f;

        for (int L = 1; L <= max_order; L++) {
            for (int start = 0; start <= 16 - L; start++) {
                uint32_t bucket = hash_ngram(xi + start, L, num_buckets);
                const float *e = emb + (long)bucket * emb_dim;
                for (int d = 0; d < emb_dim; d++) feat[d] += e[d];
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int d = 0; d < emb_dim; d++) sum += feat[d] * W[(long)d * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```