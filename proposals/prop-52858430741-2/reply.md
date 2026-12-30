```hypothesis
Family: label-conv1d (1D convolution + global max-pooling + linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model on
per-sample z-scores cannot capture. A few short learned filters (K=16, L=7) with max-pooling detect these
motifs anywhere in the 64-sample window. The model has ~300 parameters, trains in seconds, and runs in
~2K cycles/item. If dev accuracy does not beat label-linear by ≥0.5%, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D conv (K filters, length L) -> global max-pool -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports float32 weights."""
import json, math, struct, sys

import numpy as np

K, L = 16, 7               # 16 filters of length 7
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
MAGIC = 0x434F4E56         # "CONV"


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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)   # (n, 64)

    # parameters
    Wf = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)   # (K, L)
    bf = np.zeros(K, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)   # (K, 2)
    b2 = np.zeros(C, np.float32)

    params = [Wf, bf, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xn.shape[0]
    steps = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                     # (b, 64)
            yy = y[idx]

            # forward: conv1d valid -> (b, K, 64-L+1)
            b = x.shape[0]
            T = 64 - L + 1
            conv = np.zeros((b, K, T), np.float32)
            for k in range(K):
                for t in range(T):
                    conv[:, k, t] = bf[k] + np.dot(x[:, t:t+L], Wf[k])
            feat = conv.max(axis=2)                     # (b, K)
            logits = feat @ W2 + b2                     # (b, 2)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(b), yy] -= 1.0
            prob /= b

            # gradients
            gW2 = feat.T @ prob                         # (K, 2)
            gb2 = prob.sum(axis=0)                      # (2,)
            gfeat = prob @ W2.T                         # (b, K)

            # back through max-pool: route gradient to max position
            gconv = np.zeros_like(conv)
            max_pos = conv.argmax(axis=2)               # (b, K)
            for i in range(b):
                for k in range(K):
                    gconv[i, k, max_pos[i, k]] = gfeat[i, k]

            # back through conv
            gWf = np.zeros_like(Wf)
            gbf = np.zeros_like(bf)
            for k in range(K):
                for t in range(T):
                    gWf[k] += x[:, t:t+L].T @ gconv[:, k, t:t+1]
                gbf[k] = gconv[:, k, :].sum()

            grads = [gWf, gbf, gW2, gb2]

            # Adam update
            steps += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** steps)
                v_hat = v / (1 - 0.999 ** steps)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, L, mu[64], sd[64], Wf[K][L], bf[K], W2[K][2], b2[2]
    out = struct.pack("<4i", MAGIC, d, K, L)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3];
    if (d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int C = 2;
    long expected = 16L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *Wf = sd + d;
    const float *bf = Wf + (long)K * L;
    const float *W2 = bf + K;
    const float *b2 = W2 + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float feat[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mu[j]) / sd[j];

        /* conv1d + max-pool */
        int T = d - L + 1;
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = bf[f];
                for (int l = 0; l < L; l++)
                    sum += xn[t + l] * Wf[(long)f * L + l];
                if (sum > maxv) maxv = sum;
            }
            feat[f] = maxv;
        }

        /* linear head */
        logits[0] = b2[0]; logits[1] = b2[1];
        for (int f = 0; f < K; f++) {
            logits[0] += feat[f] * W2[(long)f * C + 0];
            logits[1] += feat[f] * W2[(long)f * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```