```hypothesis
Family: label-fm (Factorization Machine on the 14 raw byte features with K=8 latent factors).
Why: The Adult task has 14 heterogeneous fields (mix of ordinal-binned and categorical); a linear model misses pairwise interactions (e.g., education×occupation). FM shares a K-dim embedding per field-value, adding only ~115 KB over linear, and captures all pairwise interactions in O(d²K) time. With d=14, K=8 this is ~91 dot-products of length 8 per item – cheaper than label-mlp16's hidden layer.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2500 (label-mlp16 territory).
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Parameters: class-specific linear, shared embeddings
    w = (rng.uniform(-0.01, 0.01, (C, d, 256))).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, K))).astype(np.float32)

    params = [w, b, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(yy)

            # Linear scores (B, C)
            linear = b + np.sum(w[:, np.arange(d), x.T], axis=1).T

            # Embeddings (B, d, K)
            emb = V[np.arange(d), x.T].transpose(1, 0, 2)

            # Pairwise sum_{i<j} <emb_i, emb_j>  (B,)
            sum_emb = emb.sum(axis=1)
            sum_emb_sq = (emb * emb).sum(axis=1)
            pairwise = 0.5 * ((sum_emb * sum_emb - sum_emb_sq).sum(axis=1))

            scores = linear + pairwise[:, np.newaxis]

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(B), yy] -= 1.0
            grad_scores /= B

            # Linear grads
            gw = np.zeros_like(w)
            for c in range(C):
                for j in range(d):
                    np.add.at(gw[c, j], x[:, j], grad_scores[:, c])
            gb = grad_scores.sum(axis=0)

            # Embedding grads
            gV = np.zeros_like(V)
            g_pair = grad_scores.sum(axis=1)
            grad_emb = g_pair[:, np.newaxis, np.newaxis] * (sum_emb[:, np.newaxis, :] - emb)
            for j in range(d):
                np.add.at(gV[j], x[:, j], grad_emb[:, j, :])

            # L2
            gw += L2 * w
            gV += L2 * V

            grads = [gw, gb, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, K, C; then b[C], w[C*d*256], V[d*256*K] (all float32 LE)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += b.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *b = (const float *)(hd + 4);
    const float *w = b + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score0 = b[0], score1 = b[1];
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            score0 += w[(0 * d + j) * 256 + val];
            score1 += w[(1 * d + j) * 256 + val];
        }

        float pair = 0.0f;
        for (int ii = 0; ii < d; ii++) {
            const float *vi = V + ((long)ii * 256 + xi[ii]) * K;
            for (int jj = ii + 1; jj < d; jj++) {
                const float *vj = V + ((long)jj * 256 + xi[jj]) * K;
                float dot = 0.0f;
                for (int kk = 0; kk < K; kk++) dot += vi[kk] * vj[kk];
                pair += dot;
            }
        }
        score0 += pair; score1 += pair;

        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```