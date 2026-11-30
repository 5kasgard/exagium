```hypothesis
We propose a Factorization Machine family "label-fm" with embedding size 8. FMs model pairwise feature interactions via low-rank embeddings, which are known to be effective on tabular data like Adult where combinations (e.g., education × occupation) matter. The inference cost is O(d·k) per item (d=14 features, k=8), comparable to a tiny MLP, but with a stronger inductive bias for interactions. If it fails to beat label-linear on dev accuracy, it would indicate that the ordinal inductive bias of label-linear (z-scored bins) is critical and that pure categorical treatment of ordinal features loses too much signal.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only. Binary FM with k=8 embeddings per feature value.
Weights: magic, d, k, C=2; float32 w0, linear[d][256], emb[d][256][k], emb_sqnorm[d][256]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    n = X.shape[0]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute squared norms of embeddings for speed (updated each step)
    emb_sqnorm = np.sum(emb * emb, axis=2)  # (d, 256)

    max_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            lin_part = w0 + np.sum(linear[np.arange(d), xb.T], axis=0)  # (B,)
            sum_emb = np.sum(emb[np.arange(d), xb.T], axis=0)            # (B, K)
            sum_sq = np.sum(emb_sqnorm[np.arange(d), xb.T], axis=0)      # (B,)
            inter = 0.5 * (np.sum(sum_emb * sum_emb, axis=1) - sum_sq)   # (B,)
            f = lin_part + inter                                         # (B,)

            # Labels to +/-1
            ypm = 2 * yb - 1  # -1 or +1
            # Logistic loss gradient: dL/df = -y * sigmoid(-y*f)
            z = -ypm * f
            sig = 1.0 / (1.0 + np.exp(-z))
            grad_f = -ypm * sig  # (B,)

            # L2 regularization gradients (on linear and emb)
            # We'll add L2 * param later

            # Backprop
            # w0
            gw0 = np.mean(grad_f) + L2 * w0
            # linear
            # grad_linear[j, v] = mean_{i: xb[i,j]==v} grad_f[i] + L2 * linear[j,v]
            glin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        glin[j, v] = np.mean(grad_f[mask]) + L2 * linear[j, v]
            # emb
            # grad_emb[j, v, :] = mean_{i: xb[i,j]==v} grad_f[i] * (sum_emb[i] - emb[j,v]) + L2 * emb[j,v]
            gemb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        # sum_emb[mask] is (M, K), emb[j,v] is (K,)
                        diff = sum_emb[mask] - emb[j, v]  # (M, K)
                        # grad_f[mask] is (M,), broadcast to (M, K)
                        gemb[j, v] = np.mean(grad_f[mask, None] * diff, axis=0) + L2 * emb[j, v]

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * glin
            v_lin = beta2 * v_lin + (1 - beta2) * glin * glin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * gemb
            v_emb = beta2 * v_emb + (1 - beta2) * gemb * gemb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update squared norms
            emb_sqnorm = np.sum(emb * emb, axis=2)

    # Finalize: recompute emb_sqnorm
    emb_sqnorm = np.sum(emb * emb, axis=2).astype(np.float32)

    # Write weights.bin
    magic = 0x464D5442  # "BTMF" little-endian
    header = struct.pack("<4i", magic, d, K, C)
    # Order: w0, linear (d*256), emb (d*256*K), emb_sqnorm (d*256)
    out = header
    out += np.array([w0], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += emb_sqnorm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x464D5442), d, k, C=2; float32 w0, linear[d][256], emb[d][256][k], emb_sqnorm[d][256]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K + (long)d * 256);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float w0 = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;
    const float *emb_sqnorm = emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int u = 0; u < K; u++) sum_emb[u] = 0.0f;
        float sum_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) sum_emb[u] += e[u];
            sum_sq += emb_sqnorm[(long)j * 256 + v];
        }

        float dot = 0.0f;
        for (int u = 0; u < K; u++) dot += sum_emb[u] * sum_emb[u];
        float inter = 0.5f * (dot - sum_sq);
        float f = lin + inter;

        unsigned char pred = (f > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```