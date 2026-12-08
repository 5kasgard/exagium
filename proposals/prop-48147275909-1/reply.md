```hypothesis
Family: label-hashngram (hashed n-gram logistic regression). It extracts all character n-grams (1..4) from the 16-byte context, hashes them into a fixed-size table (2^18 entries), and learns a linear classifier on top with Adam. This captures variable-length local dependencies like Kneser-Ney but with learned interpolation via hash collisions and distributed representations. If dev accuracy < 0.50 the hypothesis fails.
```
```python
"""Hashed n-gram logistic regression for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x484E474D, int32 H, C, max_ngram; float32 W[H*C], b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H = 1 << 18          # hash table size 262144
MAX_NGRAM = 4        # maximum n-gram length
LR = 0.01
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
BATCH = 64
EPOCHS = 10
SEED = 1

FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193
MAGIC = 0x484E474D  # "HNGM"

def fnv1a_32(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    N = len(X_recs)
    # Convert to uint8 arrays
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(N, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Precompute n-gram hashes for each example
    ngrams_per_ex = d + (d-1) + (d-2) + (d-3)  # 16+15+14+13 = 58
    indices = np.zeros((N, ngrams_per_ex), dtype=np.int32)
    for i in range(N):
        pos = 0
        for L in range(1, MAX_NGRAM + 1):
            for start in range(0, d - L + 1):
                h = fnv1a_32(X[i, start:start+L].tobytes()) % H
                indices[i, pos] = h
                pos += 1

    # Model parameters
    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, 0.01, size=(H, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            bs = len(idx)
            # Accumulate gradients sparsely
            grad_b = np.zeros(C, dtype=np.float32)
            grad_W_dict = {}
            for ex in idx:
                inds = indices[ex]
                # logits = b + sum W[inds]
                logits = b.copy()
                for h in inds:
                    logits += W[h]
                # softmax
                logits -= logits.max()
                exp_logits = np.exp(logits, dtype=np.float32)
                probs = exp_logits / exp_logits.sum()
                probs[y[ex]] -= 1.0
                grad_b += probs
                for h in inds:
                    if h not in grad_W_dict:
                        grad_W_dict[h] = np.zeros(C, dtype=np.float32)
                    grad_W_dict[h] += probs
            # Adam update for used weights
            t += 1
            for h, gr in grad_W_dict.items():
                mW[h] = BETA1 * mW[h] + (1 - BETA1) * gr
                vW[h] = BETA2 * vW[h] + (1 - BETA2) * (gr * gr)
                m_hat = mW[h] / (1 - BETA1 ** t)
                v_hat = vW[h] / (1 - BETA2 ** t)
                W[h] -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # Adam update for bias (dense)
            mb = BETA1 * mb + (1 - BETA1) * grad_b
            vb = BETA2 * vb + (1 - BETA2) * (grad_b * grad_b)
            m_hat_b = mb / (1 - BETA1 ** t)
            v_hat_b = vb / (1 - BETA2 ** t)
            b -= LR * m_hat_b / (np.sqrt(v_hat_b) + EPS)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", MAGIC, H, C, MAX_NGRAM))
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* Hashed n-gram logistic regression inference.
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

/* FNV-1a 32-bit hash */
static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474D) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], C = hd[2], MAX_NGRAM = hd[3];
    if (C < 1 || C > 256 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    unsigned char *out_buf = malloc(N);

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) acc[c] = b[c];

        for (int L = 1; L <= MAX_NGRAM; L++) {
            for (int start = 0; start <= 16 - L; start++) {
                uint32_t h = fnv1a_32(xi + start, L) % (uint32_t)H;
                const float *wrow = W + (long)h * C;
                for (int c = 0; c < C; c++) acc[c] += wrow[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (acc[c] > acc[best]) best = (unsigned char)c;
        out_buf[i] = best;
    }

    for (long i = 0; i < N; i++)
        put_rec(stdout, &out_buf[i], 1);

    return 0;
}
```