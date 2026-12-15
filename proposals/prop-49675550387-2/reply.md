```hypothesis
Family: label-fm (Factorization Machine with per-feature-value embeddings).
Why: Adult has 14 features each quantized to 256 bins; a low-rank FM captures pairwise interactions with O(k·d) inference (k=8, d=14) and fits in ~35k parameters. Logistic regression (label-linear) misses interactions; GBDT is slower. FM should beat 0.8524 accuracy while staying near linear's latency.
Failure signal: dev accuracy ≤ 0.8524 or Ir/item > 2× label-linear.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C, bias, linear[d*256], emb[d*256*k] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, K = 1, 0.01, 1e-4, 256, 600000, 100, 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_term = bias + linear[np.arange(d), xb.T].sum(axis=0)  # (bsz,)
            sum_emb = emb[np.arange(d), xb.T].sum(axis=1)             # (bsz, K)
            sum_sq = (emb[np.arange(d), xb.T]**2).sum(axis=1)         # (bsz, K)
            inter = 0.5 * ((sum_emb**2 - sum_sq).sum(axis=1))         # (bsz,)
            logit = lin_term + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb) / bsz                                     # (bsz,)

            # backward
            g_bias = grad.sum()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            # linear grads
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad)

            # embedding grads
            for f in range(K):
                s_f = sum_emb[:, f]                                   # (bsz,)
                for j in range(d):
                    e = emb[j, xb[:, j], f]                           # (bsz,)
                    g = grad * (s_f - e)                              # (bsz,)
                    np.add.at(g_emb[j, :, f], xb[:, j], g)

            # Adam update
            t += 1
            # bias
            m_bias = 0.9*m_bias + 0.1*g_bias
            v_bias = 0.999*v_bias + 0.001*g_bias*g_bias
            bias -= LR * (m_bias/(1-0.9**t)) / (math.sqrt(v_bias/(1-0.999**t)) + 1e-8)
            # linear
            m_lin = 0.9*m_lin + 0.1*g_lin
            v_lin = 0.999*v_lin + 0.001*g_lin*g_lin
            linear -= LR * (m_lin/(1-0.9**t)) / (np.sqrt(v_lin/(1-0.999**t)) + 1e-8) + LR*L2*linear
            # emb
            m_emb = 0.9*m_emb + 0.1*g_emb
            v_emb = 0.999*v_emb + 0.001*g_emb*g_emb
            emb -= LR * (m_emb/(1-0.9**t)) / (np.sqrt(v_emb/(1-0.999**t)) + 1e-8) + LR*L2*emb

    # write weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L + 4L*d*256 + 4L*d*256*K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float*)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d*256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = *bias;
        for (int j = 0; j < d; j++) lin += linear[j*256 + xi[j]];

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float e = emb[((long)j*256 + xi[j])*K + f];
                sum += e; sum_sq += e*e;
            }
            inter += 0.5f * (sum*sum - sum_sq);
        }
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```