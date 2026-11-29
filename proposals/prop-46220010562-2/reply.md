```hypothesis
Family: label-ngram (unigrams + hashed bigrams, linear).  
Why: Character-level language modeling benefits from local n-gram statistics. Adding bigram features (15 adjacent pairs, hashed to 256 buckets) gives the linear model pairwise context without blowing up the parameter count (31 features × 256 × 65 ≈ 2 MB). The hashing is deterministic and fast.  
Failure signal: If dev accuracy ≤ 0.3375 (label-linear), the bigram hashing discards too much information or a linear model cannot exploit it.
```

```python
"""label-ngram: linear model on unigrams + hashed bigrams for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x4E47524D, orig_d, feat_d, H, C; float32 T[feat_d][256][W], b1[W] (W=C for H=0)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4E47524D  # "NGRM"
H = 0  # linear only


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    orig_d = card["input"]["bytes"]  # 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, orig_d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Build feature matrix: unigrams (orig_d) + bigrams (orig_d-1) hashed to 256
    n = X.shape[0]
    feat_d = orig_d + (orig_d - 1)  # 31
    X2 = np.zeros((n, feat_d), dtype=np.uint8)
    X2[:, :orig_d] = X
    for i in range(orig_d - 1):
        # hash bigram to 0..255
        X2[:, orig_d + i] = (X[:, i].astype(np.uint16) * 256 + X[:, i + 1]) % 256

    # One-hot encoding: each feature is categorical 0..255 -> identity matrix
    # We'll directly construct Z as (n, feat_d * 256) with 1-hot columns
    Z = np.zeros((n, feat_d * 256), dtype=np.float32)
    for j in range(feat_d):
        Z[np.arange(n), j * 256 + X2[:, j]] = 1.0

    k = Z.shape[1]
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Prepare per-feature lookup tables T[feat_d][256][C]
    T = np.zeros((feat_d, 256, C), dtype=np.float32)
    for j in range(feat_d):
        T[j] = W1[j * 256:(j + 1) * 256]

    # Write weights.bin
    out = struct.pack("<5i", MAGIC, orig_d, feat_d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ngram inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (orig_d). Features: 16 unigrams + 15 bigrams hashed to 256.
 * Weights format: magic 0x4E47524D, orig_d, feat_d, H, C; float32 T[feat_d][256][W], b1[W]; if H: W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4E47524D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int orig_d = hd[1], feat_d = hd[2], H = hd[3], C = hd[4];
    int W = H ? H : C;
    long expected = 20L + 4L * ((long)feat_d * 256 * W + W + (H ? (long)H * C + C : 0));
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)feat_d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *s = H ? malloc(sizeof(float) * C) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != orig_d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, orig_d); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];

        /* unigrams */
        for (int j = 0; j < orig_d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        /* bigrams */
        for (int j = 0; j < orig_d - 1; j++) {
            uint8_t bigram = (xi[j] * 256 + xi[j + 1]) % 256;
            const float *t = T + ((long)(orig_d + j) * 256 + bigram) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```