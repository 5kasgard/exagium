```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions captures feature interactions missing in linear models, while remaining faster and smaller than GBDT or MLP. The adult dataset has known feature interactions (e.g., education and occupation). An FM with k=8 should exceed label-linear accuracy (0.8524) and approach label-mlp16 (0.8591) at lower inference cost (linear in k*d). If it fails to beat label-linear, the interactions are not beneficial or the model overfits.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot-product interactions.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
All 14 columns treated as categorical with 256 values. Embedding size k=8. Adam lr=1e-3, L2=1e-4, batch=256, epochs=30.
Exported: int32 magic 0x464D31, d, k, C; float32 w0, W[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 256, 30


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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            linear = w0 + W[np.arange(d)[:, None], xb.T].sum(axis=0)          # (bsz,)
            embed = V[np.arange(d)[:, None], xb.T]                             # (d, bsz, K)
            embed_sum = embed.sum(axis=0)                                      # (bsz, K)
            embed_sq_sum = (embed * embed).sum(axis=0)                         # (bsz, K)
            inter = 0.5 * ((embed_sum * embed_sum - embed_sq_sum).sum(axis=1)) # (bsz,)
            logits = linear + inter
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb) / bsz                                              # (bsz,)

            # gradients
            gw0 = grad.sum()
            gW = np.zeros_like(W)
            np.add.at(gW, (np.arange(d)[:, None], xb.T), grad)
            # d inter / d V[j,c] = grad * (embed_sum - V[j,c])
            gV = np.zeros_like(V)
            diff = embed_sum[:, None, :] - embed                                 # (d, bsz, K)
            np.add.at(gV, (np.arange(d)[:, None], xb.T, slice(None)), grad[:, None] * diff)

            # L2
            gW += 2 * L2 * W
            gV += 2 * L2 * V

            t += 1
            # Adam update
            def adam_step(param, m, v, g):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                return param, m, v

            w0, m_w0, v_w0 = adam_step(w0, m_w0, v_w0, gw0)
            W, m_W, v_W = adam_step(W, m_W, v_W, gW)
            V, m_V, v_V = adam_step(V, m_V, v_V, gV)

    # pack weights: magic, d, k, C, w0, W, V
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (categories 0..255). Output: one byte class (0/1).
 * Weights format: int32 magic 0x464D31, d, k, C; float32 w0, W[d*256], V[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *W = p; p += d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *embed_sum = malloc(sizeof(float) * k);
    float *embed_sq_sum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        for (int f = 0; f < k; f++) embed_sum[f] = embed_sq_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            int cat = xi[j];
            linear += W[(long)j * 256 + cat];
            const float *v = V + ((long)j * 256 + cat) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                embed_sum[f] += val;
                embed_sq_sum[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += embed_sum[f] * embed_sum[f] - embed_sq_sum[f];
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```