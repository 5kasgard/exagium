```hypothesis
Family: poly-logistic — degree-2 polynomial-feature multinomial logistic regression (a "label-poly" family, distinct from all listed families).
Pixels are z-scored; features are [z_j, z_j^2, z_j*z_k (j<k)] (2144 features). Train with Adam cross-entropy exactly like the
label-linear family (proven stable here), then export mu/inv-sd and the linear model over the expanded basis.
Why it should do well: optdigits digits are nearly separable by quadratic boundaries; earlier poly proposals hit 0.9895,
above label-gbdt's 0.9791. Cost is low because the 2016 cross products z_j*z_k are shared across all 10 classes, and the
per-class score is one dot product over a feature-major weight matrix (~23k mults/item, under gbdt's 41.7k Ir/item).
Failure signature: if dev accuracy lands near label-linear (~0.96) or below 0.9791, quadratic interactions do not help
beyond what mlp16 already captures and the family should be dropped.
```

```python
"""Poly-logistic family for label tasks with fixed-size byte items (degree-2 multinomial logistic).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pixels z-scored; features [z_j, z_j^2, z_j*z_k for j<k] in np.triu_indices(d,1) order. Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)). Weights file: int32 magic 0x31594350, d, C, NF; float32 mu[d],
isd[d]; float32 W[NF][C] feature-major; float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31594350  # "PCY1" little-endian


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    isd = (1.0 / sd).astype(np.float32)
    mu = mu.astype(np.float32)
    Z = (X - mu[None, :]) * isd[None, :]

    ij, ik = np.triu_indices(d, 1)
    P = Z[:, ij] * Z[:, ik]
    Phi = np.concatenate([Z, Z * Z, P], axis=1).astype(np.float32)
    nf = Phi.shape[1]

    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Phi[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            Pr = np.exp(S)
            Pr /= Pr.sum(axis=1, keepdims=True)
            Pr[np.arange(len(yy)), yy] -= 1.0
            g = (Pr / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, C, nf)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Poly-logistic family: ./infer weights.bin in.rec N
 * Score_c = b_c + sum_f F[f] * W[f][C+c], F = [z_j, z_j^2, z_j*z_k (j<k)] with z = (x-mu)*isd.
 * Weights file: int32 magic 0x31594350, d, C, NF; float32 mu[d], isd[d], W[NF*C] feature-major, b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31594350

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, C, NF;
    memcpy(&mg, wb + 0, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&NF, wb + 12, 4);
    if (mg != MAGIC || d < 1 || d > 65536 || C < 1 || C > 256 || d > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long npair = (long)d * (d - 1) / 2;
    long nf = (long)d + d + npair;
    if (NF != nf || nw != 16L + 8L * d + 4L * (nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *isd = mu + d, *W = isd + d, *b = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *F = malloc(sizeof(float) * nf);
    float *s = malloc(sizeof(float) * C);
    long pairbase = 2L * d;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float z = ((float)xi[j] - mu[j]) * isd[j];
            F[j] = z;
            F[d + j] = z * z;
        }
        long p = pairbase;
        for (int j = 0; j < d; j++) {
            float zj = F[j];
            for (int kk = j + 1; kk < d; kk++) F[p++] = zj * F[kk];
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        const float *w = W;
        for (long f = 0; f < nf; f++, w += C) {
            float v = F[f];
            for (int c = 0; c < C; c++) s[c] += v * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```