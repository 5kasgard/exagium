```hypothesis
Family: label-hashngram (linear model on hashed n-gram features, lengths 1–4).
Why: Kneser-Ney is a generative smoothed n-gram model; a discriminative linear model on the same n-grams with learned weights, regularization, and collision‑robust hashing can re‑weight contexts more flexibly and often surpasses it on held‑out data.
Failure signal: if dev accuracy ≤ 0.51 the hashing/discriminative approach does not beat the strong Kneser‑Ney baseline.
```

```python
"""Hash n-gram linear model for fixed-byte-context language tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: all contiguous n-grams (1..N) from the context, hashed into V buckets with FNV-1a.
Model: linear (logistic regression) with Adam, L2 regularization.
Weights format: magic 0x484E4748, V, C, N, d; float32 W[V][C], b[C] (little-endian)."""
import json, math, struct, sys

import numpy as np

V = 2048          # hash vocabulary size
N = 4             # max n-gram length
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x484E4748  # "HNGH"

def fnv1a_32(data: bytes) -> int:
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_ngrams(ctx: bytes, max_n: int):
    L = len(ctx)
    for n in range(1, max_n + 1):
        for i in range(L - n + 1):
            yield ctx[i:i+n]

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Build dense feature matrix (n x V)
    Z = np.zeros((n, V), dtype=np.float32)
    for i in range(n):
        ctx = X[i].tobytes()
        for ng in extract_ngrams(ctx, N):
            bucket = fnv1a_32(ng) % V
            Z[i, bucket] += 1.0

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (V, C)) * math.sqrt(6.0 / V)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    out = struct.pack("<5i", MAGIC, V, C, N, d)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Hash n-gram linear model inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d stored in weights). Output: one byte class index.
 * Weights format: magic 0x484E4748, V, C, N, d; float32 W[V][C], b[C]. */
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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    int V = hd[1], C = hd[2], max_n = hd[3], d = hd[4];
    if (C < 1 || C > 256 || V < 1 || d < 1 || max_n < 1) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + (long)V * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)V * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int n = 1; n <= max_n; n++) {
            for (int start = 0; start <= d - n; start++) {
                uint32_t h = fnv1a_32(xi + start, n);
                int bucket = h % V;
                const float *w_row = W + (long)bucket * C;
                for (int c = 0; c < C; c++) scores[c] += w_row[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```