```hypothesis
Family: rawfm (Factorization Machine on raw 14-byte features, K=4 embeddings).
Why: Adult has strong pairwise interactions (e.g., education × occupation, marital-status × sex) that linear models miss. A raw FM learns an embedding per feature value (256 per column) and models all pairwise dot products, capturing interactions with only ~18K params. It should beat label-linear (0.8524) on accuracy while staying under ~2000 Ir/item (vs label-linear's 719).
Failure signal: dev accuracy ≤ 0.853 or Ir/item ≥ 3000.
```
```python
"""Raw Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Model: logit = b + sum_j w_j[x_j] + sum_{i<j} <v_i[x_i], v_j[x_j]>
Binary classification: predict 1 if logit > 0 else 0.
Weights format: magic 0x464D5241, d, K, C; float32 b, w[d][256], v[d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED, K, LR, L2, BATCH, EPOCHS = 1, 4, 0.01, 1e-4, 256, 30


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
    n, d = X.shape
    assert d == 14
    y_bin = (y * 2 - 1).astype(np.float32)  # {-1, 1}

    rng = np.random.default_rng(SEED)
    b = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    idx = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y_bin[batch_idx]
            m = len(yb)

            # forward: compute logit for each sample
            logit = np.full(m, b, dtype=np.float32)
            for j in range(d):
                logit += w[j, xb[:, j]]
            for i in range(d):
                vi = v[i, xb[:, i]]  # (m, K)
                for j in range(i + 1, d):
                    vj = v[j, xb[:, j]]
                    logit += (vi * vj).sum(axis=1)

            # logistic loss gradient: dL/dlogit = -y * sigmoid(-y * logit)
            z = -yb * logit
            sig = 1.0 / (1.0 + np.exp(-z))
            grad_logit = (-yb * sig).astype(np.float32)  # (m,)

            # gradients
            gb = grad_logit.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            for j in range(d):
                xj = xb[:, j]
                for val in range(256):
                    mask = (xj == val)
                    if mask.any():
                        gw[j, val] = grad_logit[mask].mean() + L2 * w[j, val]

            for i in range(d):
                xi = xb[:, i]
                for j in range(i + 1, d):
                    xj = xb[:, j]
                    for val_i in range(256):
                        mask_i = (xi == val_i)
                        if not mask_i.any():
                            continue
                        vi_grad = np.zeros(K, dtype=np.float32)
                        for val_j in range(256):
                            mask = mask_i & (xj == val_j)
                            if mask.any():
                                g = grad_logit[mask].mean()
                                vi_grad += g * v[j, val_j]
                                gv[j, val_j] += g * v[i, val_i] + L2 * v[j, val_j]
                        gv[i, val_i] += vi_grad + L2 * v[i, val_i]

            # update
            b -= LR * gb
            w -= LR * gw
            v -= LR * gv

    # pack weights: magic, d, K, C; b; w; v
    out = struct.pack("<4i", 0x464D5241, d, K, 2)
    out += np.array([b], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Raw Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D5241, d, K, C; float32 b, w[d][256], v[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D5241) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float b = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vi = (float *)malloc(K * sizeof(float));
    float *vj = (float *)malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = b;
        for (int j = 0; j < d; j++) logit += w[j * 256 + xi[j]];

        for (int i1 = 0; i1 < d; i1++) {
            const float *vi_ptr = v + (i1 * 256 + xi[i1]) * K;
            for (int k = 0; k < K; k++) vi[k] = vi_ptr[k];
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *vj_ptr = v + (i2 * 256 + xi[i2]) * K;
                float sum = 0.0f;
                for (int k = 0; k < K; k++) sum += vi[k] * vj_ptr[k];
                logit += sum;
            }
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```