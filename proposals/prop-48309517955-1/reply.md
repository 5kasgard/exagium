```hypothesis
Family: label-hashngram (Hashed N-gram Linear Model). Discriminative multinomial logistic regression on hashed positional n-grams (lengths 1–5) from the 16-byte context. Beats Kneser-Ney by directly optimizing accuracy, using longer n-grams without sparsity (hashing to 32k buckets), and capturing position-sensitive patterns. Fails if dev accuracy ≤ 0.5157 or Ir/item > 130k (label-gbdt cost).
```
```python
"""Hashed N-gram Linear Model for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts positional n-grams (len 1..5) from 16-byte context, hashes to 32768 buckets.
Multinomial logistic regression with Adam (lr=0.01, L2=1e-4, batch=64, epochs≤50).
Weights: int32 magic 0x484E4731, H, C, max_n; float32 b[C], W[H][C] (row-major)."""
import json, math, struct, sys

import numpy as np

H = 32768
MAX_N = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 500000, 50
FNV_OFFSET, FNV_PRIME = 0x811c9dc5, 0x01000193


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_ngram(pos, ngram_bytes):
    h = FNV_OFFSET
    h ^= pos & 0xFF; h = (h * FNV_PRIME) & 0xFFFFFFFF
    for b in ngram_bytes:
        h ^= b; h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h % H


def featurize(X, d):
    n = X.shape[0]
    rows, cols = [], []
    for i in range(n):
        ctx = X[i]
        for L in range(1, MAX_N + 1):
            for p in range(d - L + 1):
                bucket = hash_ngram(p, ctx[p:p+L])
                rows.append(i); cols.append(bucket)
    return np.array(rows, np.int32), np.array(cols, np.int32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]; d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    rows, cols = featurize(X, d)
    n = X.shape[0]
    W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            yy = y[idx]
            msk = (rows[:, None] == idx).any(axis=1)
            b_rows = rows[msk]; b_cols = cols[msk]
            # map global idx to batch idx
            idx_map = {v: k for k, v in enumerate(idx)}
            batch_rows = np.array([idx_map[r] for r in b_rows], np.int32)

            logits = np.zeros((len(idx), C), np.float32)
            np.add.at(logits, (batch_rows, slice(None)), W[b_cols])
            logits += b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            gW = np.zeros_like(W); gb = grad_logits.sum(axis=0)
            np.add.at(gW, b_cols, grad_logits[batch_rows])
            gW += L2 * W

            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x484E4731, H, C, MAX_N)
    out += b.astype("<f4").tobytes() + W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Hashed N-gram Linear Model: ./infer weights.bin in.rec N
 * Input: d=16 bytes. Features: all positional n-grams len 1..5 hashed to H buckets.
 * Weights: magic 0x484E4731, H, C, max_n; float32 b[C], W[H][C] (row-major).
 * Output: one byte per record (argmax class). */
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

static uint32_t fnv1a_32(uint32_t h, unsigned char b) {
    h ^= b; return h * 0x01000193u;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], C = hd[2], max_n = hd[3];
    if (C < 1 || C > 256 || max_n < 1 || max_n > 16 || H <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 16L + 4L * C + 4L * (long)H * C;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *b = (const float *)(hd + 4);
    const float *W = b + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    const int d = 16;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(sc, b, sizeof(float) * C);
        for (int L = 1; L <= max_n; L++) {
            for (int p = 0; p <= d - L; p++) {
                uint32_t h = 0x811c9dc5u;
                h = fnv1a_32(h, (unsigned char)p);
                for (int o = 0; o < L; o++) h = fnv1a_32(h, xi[p + o]);
                int bucket = h % (uint32_t)H;
                const float *wrow = W + (long)bucket * C;
                for (int c = 0; c < C; c++) sc[c] += wrow[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```