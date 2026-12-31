```hypothesis
Family: label-fm (Factorization Machine with field-aware embeddings).
Why: Adult income classification has strong pairwise feature interactions (e.g., education×occupation, marital-status×relationship). FM captures all pairwise interactions via low-rank embeddings (K=8), adding only ~32K parameters. It is more expressive than linear but cheaper than MLP/GBDT. The quantized ordinal and categorical columns are naturally treated as fields.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2x.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = Xb.shape[0]

            linear = w0 + np.sum(w[np.arange(d), Xb.T], axis=0)
            emb = np.stack([V[c, Xb[:, c]] for c in range(d)], axis=1)
            emb_sum = emb.sum(axis=1)
            emb_sq_sum = (emb**2).sum(axis=1)
            inter = 0.5 * np.sum(emb_sum**2 - emb_sq_sum, axis=1)
            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))

            dp = p - yb
            dlogit = dp.astype(np.float32)

            dw0 = dlogit.mean()

            dw = np.zeros_like(w)
            for c in range(d):
                np.add.at(dw[c], Xb[:, c], dlogit)

            dV = np.zeros_like(V)
            grad_emb = dlogit[:, None, None] * (emb_sum[:, None, :] - emb)
            for c in range(d):
                for k in range(K):
                    np.add.at(dV[c, :, k], Xb[:, c], grad_emb[:, c, k])

            dw += L2 * w
            dV += L2 * V

            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * dw0
            v_w0 = 0.999 * v_w0 + 0.001 * dw0 * dw0
            w0 -= LR * (m_w0 / (1 - 0.9**t)) / (np.sqrt(v_w0 / (1 - 0.999**t)) + 1e-8)

            m_w = 0.9 * m_w + 0.1 * dw
            v_w = 0.999 * v_w + 0.001 * dw * dw
            w -= LR * (m_w / (1 - 0.9**t)) / (np.sqrt(v_w / (1 - 0.999**t)) + 1e-8)

            m_V = 0.9 * m_V + 0.1 * dV
            v_V = 0.999 * v_V + 0.001 * dV * dV
            V -= LR * (m_V / (1 - 0.9**t)) / (np.sqrt(v_V / (1 - 0.999**t)) + 1e-8)

    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 1L + (long)d * 256 + (long)d * 256 * K;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * K);
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        for (int c = 0; c < d; c++) {
            linear += w[c * 256 + xi[c]];
        }
        for (int k_idx = 0; k_idx < K; k_idx++) {
            emb_sum[k_idx] = 0.0f;
            emb_sq_sum[k_idx] = 0.0f;
        }
        for (int c = 0; c < d; c++) {
            const float *vc = V + ((long)c * 256 + xi[c]) * K;
            float *ec = emb + c * K;
            for (int k_idx = 0; k_idx < K; k_idx++) {
                float val = vc[k_idx];
                ec[k_idx] = val;
                emb_sum[k_idx] += val;
                emb_sq_sum[k_idx] += val * val;
            }
        }
        float inter = 0.0f;
        for (int k_idx = 0; k_idx < K; k_idx++) {
            float s = emb_sum[k_idx];
            inter += 0.5f * (s * s - emb_sq_sum[k_idx]);
        }
        float logit = linear + inter;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```