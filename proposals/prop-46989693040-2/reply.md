```hypothesis
Family: label-fm (Factorization Machine). 
Adult has 14 mixed ordinal/categorical features, each encoded as a byte (0-255). A Factorization Machine captures pairwise feature interactions via low-rank embeddings (dim k=8), which logistic regression misses. It should beat label-linear (0.8524) on accuracy while staying fast: inference is O(d*k*C) ≈ 224 multiply-adds/item. If dev accuracy ≤ 0.853, the interaction modeling is insufficient for this task.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3130, d, k, C; float32 w[d][256][C], E[d][256][k][C]."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # w: [d, 256, C], E: [d, 256, K, C]
    w = np.zeros((d, 256, C), dtype=np.float32)
    E = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)

    # Adam state
    mw, mE = np.zeros_like(w), np.zeros_like(E)
    vw, vE = np.zeros_like(w), np.zeros_like(E)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Gather embeddings for batch: [bsz, d, K, C]
            Eb = E[xb]  # (bsz, d, K, C)
            # Linear term: [bsz, C]
            linear = w[xb].sum(axis=1)  # (bsz, C)
            # FM interaction: 0.5 * sum_f ( (sum_d Eb[:,d,f,c])^2 - sum_d Eb[:,d,f,c]^2 )
            sum_E = Eb.sum(axis=1)                 # [bsz, K, C]
            sum_E2 = (Eb * Eb).sum(axis=1)         # [bsz, K, C]
            interaction = 0.5 * ((sum_E * sum_E - sum_E2).sum(axis=1))  # [bsz, C]

            logits = linear + interaction  # [bsz, C]

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad = probs / bsz  # [bsz, C]

            # Gradient w.r.t linear weights: for each sample, each feature, each class
            # grad_w[d, v, c] += sum_{i: xb[i,d]==v} grad[i,c]
            # Use scatter add via loop over features (d=14 small)
            gw = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]  # [bsz]
                for c in range(C):
                    np.add.at(gw[j, :, c], vals, grad[:, c])

            # Gradient w.r.t embeddings:
            # dL/dE_{i,j,f,c} = grad_{i,c} * (sum_{j'} E_{i,j',f,c} - E_{i,j,f,c})
            # Vectorized:
            # sum_E: [bsz, K, C], Eb: [bsz, d, K, C]
            # diff = sum_E[:, None, :, :] - Eb  # [bsz, d, K, C]
            # gE = grad[:, None, None, :] * diff  # [bsz, d, K, C]
            # Then accumulate over batch: gE_total[d, v, f, c] += sum_{i: xb[i,d]==v} gE[i, d, f, c]
            diff = sum_E[:, None, :, :] - Eb  # [bsz, d, K, C]
            gE_batch = grad[:, None, None, :] * diff  # [bsz, d, K, C]

            gE = np.zeros_like(E)
            for j in range(d):
                vals = xb[:, j]  # [bsz]
                for f in range(K):
                    for c in range(C):
                        np.add.at(gE[j, :, f, c], vals, gE_batch[:, j, f, c])

            # Add L2
            gw += L2 * w
            gE += L2 * E

            t += 1
            # Adam update
            beta1, beta2 = 0.9, 0.999
            mw = beta1 * mw + (1 - beta1) * gw
            mE = beta1 * mE + (1 - beta1) * gE
            vw = beta2 * vw + (1 - beta2) * (gw * gw)
            vE = beta2 * vE + (1 - beta2) * (gE * gE)
            mw_hat = mw / (1 - beta1 ** t)
            mE_hat = mE / (1 - beta1 ** t)
            vw_hat = vw / (1 - beta2 ** t)
            vE_hat = vE / (1 - beta2 ** t)
            w -= LR * mw_hat / (np.sqrt(vw_hat) + 1e-8)
            E -= LR * mE_hat / (np.sqrt(vE_hat) + 1e-8)

    # Export
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += w.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: 1 byte class index (argmax).
 * Weights format: int32 magic(0x464D3130), d, K, C; float32 w[d][256][C], E[d][256][K][C]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *E = w + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_E = malloc(sizeof(float) * K * C);
    float *sum_E2 = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *wj = w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += wj[c];
        }

        // FM interaction
        for (int f = 0; f < K; f++) {
            for (int c = 0; c < C; c++) {
                sum_E[f * C + c] = 0.0f;
                sum_E2[f * C + c] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            const float *Ej = E + ((long)j * 256 + xi[j]) * K * C;
            for (int f = 0; f < K; f++) {
                for (int c = 0; c < C; c++) {
                    float v = Ej[f * C + c];
                    sum_E[f * C + c] += v;
                    sum_E2[f * C + c] += v * v;
                }
            }
        }
        for (int f = 0; f < K; f++) {
            for (int c = 0; c < C; c++) {
                float s = sum_E[f * C + c];
                scores[c] += 0.5f * (s * s - sum_E2[f * C + c]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores); free(sum_E); free(sum_E2);
    return 0;
}
```