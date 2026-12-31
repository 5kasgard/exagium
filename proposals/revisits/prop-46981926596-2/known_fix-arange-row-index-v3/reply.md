```hypothesis
Factorization Machine (FM) with 8-dimensional embeddings per feature value. FM captures pairwise interactions (crucial for Adult, e.g., education×occupation) while keeping inference at O(d·k)=14×8=112 multiply-adds per record — faster than label-mlp16 and only slightly above label-linear. Trained with Adam (lr=0.01, L2=1e-4) for 100 epochs, deterministic. If dev accuracy ≤0.8524 (label-linear) or instr/item > label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: embeddings + pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D0001, d, k, C
  float bias
  float linear[d*256]
  float embeddings[d*256*k]"""
import json, math, struct, sys
import numpy as np

SEED = 1
K = 8
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 100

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)

            # gather
            lin = linear[np.arange(d), xb.T].T                 # (b, d)
            e   = emb[np.arange(d), xb.T].transpose(1,0,2)     # (b, d, k)

            linear_sum = lin.sum(axis=1)                       # (b,)
            s_vec = e.sum(axis=1)                              # (b, k)
            inter = 0.5 * ((s_vec**2).sum(axis=1) - (e**2).sum(axis=(1,2)))  # (b,)

            z = bias + linear_sum + inter
            p = 1.0 / (1.0 + np.exp(-z))
            gz = (p - yb).astype(np.float32)                   # (b,)

            # gradients
            g_bias = gz.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            # scatter-add for linear
            np.add.at(g_lin, (np.arange(d)[:,None], xb.T), gz[None,:] / BATCH)
            # scatter-add for embeddings
            # g_emb[j, v, :] += (gz[:,None] * (s_vec - e[:,j,:])).sum(axis=0) / BATCH
            for j in range(d):
                vals = xb[:, j]
                diff = s_vec - e[:, j, :]                      # (b, k)
                grad = gz[:, None] * diff                      # (b, k)
                np.add.at(g_emb[j], vals, grad / BATCH)

            # L2
            g_lin += L2 * linear
            g_emb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            # embeddings
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # write weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class (0/1). */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], k = hdr[2], C = hdr[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hdr + 4);
    float bias = *p++;
    const float *linear = p; p += d * 256;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s_vec = calloc(k, sizeof(float));
    float *s_sq  = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        memset(s_vec, 0, k * sizeof(float));
        memset(s_sq, 0, k * sizeof(float));
        float lin_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int l = 0; l < k; l++) {
                float ev = e[l];
                s_vec[l] += ev;
                s_sq[l]  += ev * ev;
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < k; l++) {
            float s = s_vec[l];
            inter += 0.5f * (s * s - s_sq[l]);
        }
        float logit = bias + lin_sum + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```