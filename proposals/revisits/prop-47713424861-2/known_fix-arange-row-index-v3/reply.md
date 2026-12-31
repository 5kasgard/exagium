```hypothesis
Propose "label-fm": a Factorization Machine with low-rank embeddings for pairwise feature interactions.
The adult dataset mixes ordinal and categorical features; FMs capture cross-feature patterns that linear models miss.
If dev accuracy does not exceed label-linear (0.8524) or inference cost per item exceeds label-linear by >2x, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D31, d, k, C, w0, w[d*256], V[d*256*k] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    idx = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bsz = xb.shape[0]

            # Forward
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (bsz,)
            s_vec = np.sum(V[np.arange(d), xb.T], axis=1)        # (bsz, K)
            s_sq = np.sum(s_vec ** 2, axis=1)
            v_sq = np.sum(np.sum(V[np.arange(d), xb.T] ** 2, axis=1), axis=1)
            inter = 0.5 * (s_sq - v_sq)
            logit = linear + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)  # (bsz,)

            # Gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for i in range(d):
                vals = xb[:, i]
                # linear gradient
                np.add.at(g_w[i], vals, grad)
                # interaction gradient: (s_vec - V[i, vals]) * grad[:, None]
                diff = s_vec - V[i, vals]
                np.add.at(g_V[i], vals, diff * grad[:, None])

            g_w /= bsz
            g_V /= bsz
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * g_w0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * (g_w0 * g_w0)
            m_w0_hat = m_w0 / (1 - BETA1 ** t)
            v_w0_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)

            # w
            m_w = BETA1 * m_w + (1 - BETA1) * g_w
            v_w = BETA2 * v_w + (1 - BETA2) * (g_w * g_w)
            m_w_hat = m_w / (1 - BETA1 ** t)
            v_w_hat = v_w / (1 - BETA2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + EPS)

            # V
            m_V = BETA1 * m_V + (1 - BETA1) * g_V
            v_V = BETA2 * v_V + (1 - BETA2) * (g_V * g_V)
            m_V_hat = m_V / (1 - BETA1 ** t)
            v_V_hat = v_V / (1 - BETA2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + EPS)

    # Pack weights
    magic = 0x464D31  # 'FM1'
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = *p++;
    const float *w = p; p += (size_t)d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s_vec = (float *)malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int j = 0; j < K; j++) s_vec[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear += w[(size_t)j * 256 + v];
            const float *Vj = V + ((size_t)j * 256 + v) * K;
            for (int u = 0; u < K; u++) s_vec[u] += Vj[u];
        }

        float s_sq = 0.0f, v_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *Vj = V + ((size_t)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = Vj[u];
                v_sq += val * val;
            }
        }
        for (int u = 0; u < K; u++) s_sq += s_vec[u] * s_vec[u];
        float inter = 0.5f * (s_sq - v_sq);
        float logit = linear + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```