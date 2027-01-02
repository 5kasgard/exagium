```hypothesis
Family: label-hngram (hashed n-gram neural model). It extracts all 1..3-grams from the 16-byte context, hashes them to a fixed table (65536 buckets), learns a 16-dim vector per bucket and per-class output embeddings. This captures variable-length sequential statistics like Kneser-Ney but with learned smoothing via gradient descent and low-rank factorization. Beats label-kn (0.5157) by modeling longer contexts with neural generalization; fails if hash collisions or rank-16 bottleneck lose too much information.
```
```python
import json, math, struct, sys

import numpy as np

TABLE_BITS = 16
TABLE_SIZE = 1 << TABLE_BITS
H = 16
MAX_NGRAM = 3
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
EPOCHS = 20
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
MAGIC = 0x484E4753  # 'SGNH' little-endian

def fnv1a_32(arr):
    h = FNV_OFFSET
    for b in arr:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def get_buckets(x):
    """x: 16 bytes. Return list of TABLE_SIZE-bounded bucket indices for all 1..3-grams."""
    buckets = []
    for L in range(1, MAX_NGRAM + 1):
        for pos in range(0, 17 - L):
            feat = bytearray([L, pos])
            feat.extend(x[pos:pos+L])
            buckets.append(fnv1a_32(feat) & (TABLE_SIZE - 1))
    return buckets

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    N = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(N, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)
    bucket_vecs = rng.normal(0, 0.01, (TABLE_SIZE, H)).astype(np.float32)
    out_emb = rng.normal(0, 0.01, (C, H)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_bv, v_bv = np.zeros_like(bucket_vecs), np.zeros_like(bucket_vecs)
    m_oe, v_oe = np.zeros_like(out_emb), np.zeros_like(out_emb)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute bucket lists for all examples (memory: N * 45 * 2 bytes ~ 2MB)
    all_buckets = np.zeros((N, 45), dtype=np.uint16)
    for i in range(N):
        all_buckets[i] = get_buckets(X[i])

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            bs = len(idx)
            buckets = all_buckets[idx]  # (bs, 45)

            # Forward: accumulate bucket vectors
            acc = np.zeros((bs, H), np.float32)
            for b in range(bs):
                acc[b] = bucket_vecs[buckets[b]].sum(axis=0)

            # Scores
            scores = acc @ out_emb.T + bias  # (bs, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Loss gradient
            yy = y[idx]
            grad_scores = probs
            grad_scores[np.arange(bs), yy] -= 1.0
            grad_scores /= bs

            # Backprop
            grad_out_emb = grad_scores.T @ acc + L2 * out_emb
            grad_bias = grad_scores.sum(axis=0)
            grad_acc = grad_scores @ out_emb  # (bs, H)

            # Scatter to bucket_vecs
            grad_bv = np.zeros_like(bucket_vecs)
            np.add.at(grad_bv, buckets.ravel(), np.repeat(grad_acc, 45, axis=0).reshape(-1, H))
            grad_bv += L2 * bucket_vecs

            t += 1
            # Adam updates
            for p, g, m, v in [(bucket_vecs, grad_bv, m_bv, v_bv),
                                (out_emb, grad_out_emb, m_oe, v_oe),
                                (bias, grad_bias, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    hdr = struct.pack("<6i", MAGIC, d, H, C, TABLE_SIZE, MAX_NGRAM)
    body = bucket_vecs.astype("<f4").tobytes() + out_emb.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) { h ^= data[i]; h *= 16777619u; }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E4753) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], TABLE_SIZE = hd[4], MAX_NGRAM = hd[5];
    if (d != 16 || H != 16 || C != 65 || TABLE_SIZE != 65536 || MAX_NGRAM != 3) {
        fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 24L + 4L * ((long)TABLE_SIZE * H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bucket_vecs = (const float *)(hd + 6);
    const float *out_emb = bucket_vecs + (long)TABLE_SIZE * H;
    const float *bias = out_emb + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * H);
    unsigned char feat[16 + 2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) acc[h] = 0.0f;

        for (int L = 1; L <= MAX_NGRAM; L++) {
            for (int p = 0; p <= d - L; p++) {
                feat[0] = (unsigned char)L;
                feat[1] = (unsigned char)p;
                memcpy(feat + 2, xi + p, L);
                uint32_t idx = fnv1a(feat, L + 2) & (TABLE_SIZE - 1);
                const float *bv = bucket_vecs + (long)idx * H;
                for (int h = 0; h < H; h++) acc[h] += bv[h];
            }
        }

        unsigned char best = 0;
        float best_score = -1e30f;
        for (int c = 0; c < C; c++) {
            float score = bias[c];
            const float *oe = out_emb + (long)c * H;
            for (int h = 0; h < H; h++) score += acc[h] * oe[h];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```