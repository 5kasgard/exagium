```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies are local (spike, level shift, frequency change); convolution + max-pool detects them translation-invariantly.
Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN on z-scored byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score lookup -> 8 filters x kernel 5 -> ReLU -> global max pool -> 2-class linear.
Exported as float32 little-endian: magic 0x434F4E56, d, F, K, C; table[d][256]; W[F][K]; b1[F]; W2[F][C]; b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
F, K = 8, 5          # filters, kernel size
MAGIC = 0x434F4E56   # 'CONV'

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and K <= d

    rng = np.random.default_rng(SEED)

    # per-position z-score lookup table
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    table = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sd[:, None]).astype(np.float32)  # (d,256)

    # normalized input
    Xn = table[X]  # (n,d)
    n = Xn.shape[0]

    # parameters
    W1 = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (m,d)
        m = Xb.shape[0]
        # conv
        conv_out = np.zeros((m, F, d - K + 1), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += W1[f, k] * Xb[:, k:k + conv_out.shape[2]]
            conv_out[:, f, :] += b1[f]
        np.maximum(conv_out, 0, out=conv_out)          # ReLU
        pool = conv_out.max(axis=2)                    # (m,F)
        logits = pool @ W2 + b2                        # (m,C)
        return logits, pool, conv_out

    def loss_grad(logits, yb):
        m = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(m), yb] -= 1.0
        return probs / m

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, pool, conv_out = forward(Xb)
            g = loss_grad(logits, yb)                  # (m,C)

            # grad W2, b2
            gW2 = pool.T @ g + L2 * W2
            gb2 = g.sum(axis=0)

            # grad pool
            gpool = g @ W2.T                           # (m,F)

            # grad conv_out (ReLU)
            gconv = np.zeros_like(conv_out)
            gconv[np.arange(conv_out.shape[0])[:, None, None],
                  np.arange(F)[None, :, None],
                  conv_out.argmax(axis=2)] = gpool     # max-pool gradient routed to max location

            # grad W1, b1
            gW1 = np.zeros_like(W1)
            gb1 = np.zeros_like(b1)
            for f in range(F):
                for k in range(K):
                    gW1[f, k] = np.sum(gconv[:, f, :] * Xb[:, k:k + conv_out.shape[2]]) + L2 * W1[f, k]
                gb1[f] = gconv[:, f, :].sum()

            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += table.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K != 5 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *table = (const float *)(hd + 5);
    const float *W1 = table + (long)d * 256;
    const float *b1 = W1 + (long)F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc((d - K + 1) * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // per-position z-score lookup
        for (int j = 0; j < d; j++) xn[j] = table[(long)j * 256 + xi[j]];

        // conv + ReLU + global max pool
        for (int f = 0; f < F; f++) {
            const float *w = W1 + (long)f * K;
            float maxv = -INFINITY;
            for (int p = 0; p <= d - K; p++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) sum += w[kk] * xn[p + kk];
                if (sum > maxv) maxv = sum;
            }
            pool[f] = maxv > 0 ? maxv : 0;
        }

        // linear head
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W2[(long)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```