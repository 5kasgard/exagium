```hypothesis
Family: label-fm (Factorization Machine with low-rank embeddings).  
Why: The Adult dataset mixes ordinal (binned) and categorical features; pairwise interactions between them are known to boost accuracy over linear models. A degree-2 FM captures all pairwise interactions with O(d*k) parameters (k=8), keeping inference fast.  
Failure signal: If dev accuracy does not exceed label-linear (0.8524), it suggests either k is too small or the interactions are not beneficial for this task.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3132, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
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
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]; yb = y[idx]
            bs = xb.shape[0]

            # gather weights and embeddings
            w_sel = w[np.arange(d), xb.T].T                     # (bs, d)
            V_sel = V[np.arange(d), xb.T].transpose(1, 0, 2)    # (bs, d, K)

            sumV = V_sel.sum(axis=1)                            # (bs, K)
            sumV2 = (V_sel ** 2).sum(axis=1)                    # (bs, K)

            logits = w0 + w_sel.sum(axis=1) + 0.5 * ((sumV ** 2 - sumV2).sum(axis=1))
            preds = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (preds - yb) / bs                     # (bs,)

            grad_w0 = grad_logits.sum()

            grad_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(grad_w[j], xb[:, j], grad_logits)

            grad_V = np.zeros_like(V)
            for j in range(d):
                diff = sumV - V_sel[:, j, :]                    # (bs, K)
                g = grad_logits[:, None] * diff                 # (bs, K)
                for f in range(K):
                    np.add.at(grad_V[j, :, f], xb[:, j], g[:, f])

            grad_w += L2 * w
            grad_V += L2 * V

            t += 1
            # Adam updates
            m_w0 = 0.9 * m_w0 + 0.1 * grad_w0
            v_w0 = 0.999 * v_w0 + 0.001 * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)

            m_w = 0.9 * m_w + 0.1 * grad_w
            v_w = 0.999 * v_w + 0.001 * grad_w * grad_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)

            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D3132
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2) { fprintf(stderr, "only binary classification supported\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    float *w = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);
    float *sumV2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            logit += w[j * 256 + val];
            float *v = V + (j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sumV[f] += vf;
                sumV2[f] += vf * vf;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (sumV[f] * sumV[f] - sumV2[f]);
        }
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```