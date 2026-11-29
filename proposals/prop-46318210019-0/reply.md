```hypothesis
Factorization machines model pairwise feature interactions via low-rank embeddings, which suit tabular data with many categorical columns. The FM's interaction term is computed in O(k*d) at inference, adding minimal overhead over a linear model. If dev accuracy does not exceed 0.855, the chosen embedding rank k=8 may be insufficient or interactions may not help this dataset.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 400000, 50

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
    d = X.shape[1]
    V = d * 256
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    w = np.zeros(V, dtype=np.float32)
    Vmat = (rng.normal(0, 0.01, (V, K))).astype(np.float32)
    params = [w0, w, Vmat]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    idx = np.arange(n)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            m = xb.shape[0]
            # linear term
            lin = w0 + np.sum(w[xb.ravel()].reshape(m, d), axis=1)
            # interaction term
            Vb = Vmat[xb.ravel()].reshape(m, d, K)
            sum_v = Vb.sum(axis=1)
            sum_v2 = (Vb**2).sum(axis=1)
            inter = 0.5 * ((sum_v**2 - sum_v2).sum(axis=1))
            score = lin + inter
            # sigmoid gradient
            p = 1.0 / (1.0 + np.exp(-score))
            grad = p - yb
            # gradients
            gw0 = grad.mean()
            gw = np.zeros(V, dtype=np.float32)
            np.add.at(gw, xb.ravel(), grad.repeat(d))
            gw /= m
            gV = np.zeros((V, K), dtype=np.float32)
            # interaction gradient: d(inter)/dV = (sum_v - Vb) * grad[:,None,None]
            sum_v_exp = sum_v[:, None, :]
            diff = (sum_v_exp - Vb) * grad[:, None, None]
            np.add.at(gV, xb.ravel(), diff.reshape(m*d, K))
            gV /= m
            # L2 regularization
            gw += L2 * w
            gV += L2 * Vmat
            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9**t)) / (np.sqrt(v_ / (1 - 0.999**t)) + 1e-8)
    # pack weights
    # magic: 0x464D3100 (FM1\0), d, K, C=2
    out = struct.pack("<4i", 0x464D3100, d, K, 2)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += Vmat.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long V = (long)d * 256;
    size_t expected = 16 + 4 + 4L*V + 4L*V*K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *Vmat = p + 1 + V;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = w0;
        memset(sum_v, 0, sizeof(float)*K);
        for (int j = 0; j < d; j++) {
            int idx = j*256 + xi[j];
            lin += w[idx];
            const float *v = Vmat + (long)idx * K;
            for (int kk = 0; kk < K; kk++) sum_v[kk] += v[kk];
        }
        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            int idx = j*256 + xi[j];
            const float *v = Vmat + (long)idx * K;
            for (int kk = 0; kk < K; kk++) {
                float diff = sum_v[kk] - v[kk];
                inter += diff * v[kk];
            }
        }
        inter *= 0.5f;
        float score = lin + inter;
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```