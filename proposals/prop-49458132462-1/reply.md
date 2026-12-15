```hypothesis
label-fhngram: Feature-Hashed N-gram Log-Linear Model. Maps variable-length suffix n-grams (1..8) of the 16-byte context into a fixed 2048-dim vector via signed FNV-1a hashing, then learns a linear classifier. Beats Kneser-Ney by learning soft backoff and distributed similarity between n-grams, with O(1) inference cost. Fails if collisions overwhelm signal or optimal context >8 bytes.
```
```python
"""label-fhngram: Feature-Hashed N-gram Log-Linear Model.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Extracts suffix n-grams (1..8) from 16-byte context, hashes each via FNV-1a
to 2048-dim signed feature vector, trains linear classifier with Adam."""
import json, math, struct, sys

import numpy as np

D = 2048
MAX_N = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3
MAGIC = 0x46484e47  # "FHNG"


def fnv1a_64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def featurize(contexts, d, D, max_n):
    """contexts: (N, d) uint8. Returns (N, D) float32 feature matrix."""
    N = contexts.shape[0]
    feats = np.zeros((N, D), dtype=np.float32)
    for n in range(1, max_n + 1):
        start = d - n
        for i in range(N):
            ngram = contexts[i, start:d].tobytes()
            h = fnv1a_64(ngram)
            idx = h % D
            sign = 1.0 if (h & 1) else -1.0
            feats[i, idx] += sign
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yy = y[idx]
            Z = featurize(xb, d, D, MAX_N)
            S = Z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = Z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", MAGIC, d, D, C, MAX_N)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fhngram inference: ./infer weights.bin in.rec N
 * Feature-Hashed N-gram Log-Linear Model. FNV-1a hash of suffix n-grams (1..8)
 * into 2048-dim signed features, linear classification. C11, libc+libm only. */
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

static uint64_t fnv1a_64(const unsigned char *data, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46484e47) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3], max_n = hd[4];
    if (d != 16 || D != 2048 || C != 65 || max_n != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)D * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 5);
    const float *b = W + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(D, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, D * sizeof(float));
        for (int n = 1; n <= max_n; n++) {
            const unsigned char *suffix = xi + d - n;
            uint64_t h = fnv1a_64(suffix, n);
            int idx = (int)(h % (uint64_t)D);
            float sign = (h & 1) ? 1.0f : -1.0f;
            acc[idx] += sign;
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < D; j++) {
            if (acc[j] != 0.0f) {
                float v = acc[j];
                const float *w = W + (size_t)j * C;
                for (int c = 0; c < C; c++) scores[c] += v * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(scores);
    return 0;
}
```