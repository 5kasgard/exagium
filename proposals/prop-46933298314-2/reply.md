```hypothesis
Factorization Machine (FM) with per-field per-value embeddings captures pairwise feature interactions (e.g., education × occupation, age × hours-per-week) crucial for Adult. With d=14 fields and latent dim K=4, it adds only ~560 KiB weights and ~400 FLOPs/item (vs label-linear's ~700 Ir/item), so it should exceed 0.8524 accuracy near label-linear speed. Failure: dev accuracy ≤ 0.853 or Ir/item > 1500.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 50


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
    assert C == 2

    rng = np.random.default_rng(SEED)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            linear = bias + np.sum(w[np.arange(d), xb.T], axis=0)
            v_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v_sum += v[j, xb[:, j]]
            inter = np.zeros(B, dtype=np.float32)
            for j in range(d):
                vj = v[j, xb[:, j]]
                inter += np.sum(vj * (v_sum - vj), axis=1)
            inter *= 0.5

            logits = np.clip(linear + inter, -50.0, 50.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)

            dw = np.zeros_like(w)
            dv = np.zeros_like(v)
            db = grad.sum()
            for j in range(d):
                np.add.at(dw[j], xb[:, j], grad)
                vj = v[j, xb[:, j]]
                dv_j = grad[:, None] * (v_sum - vj)
                np.add.at(dv[j], xb[:, j], dv_j)

            dw += L2 * w
            dv += L2 * v

            t += 1
            lr_t = LR * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            w -= lr_t * m_w / (np.sqrt(v_w) + eps)
            m_v = beta1 * m_v + (1 - beta1) * dv
            v_v = beta2 * v_v + (1 - beta2) * dv * dv
            v -= lr_t * m_v / (np.sqrt(v_v) + eps)
            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * db * db
            bias -= lr_t * m_b / (math.sqrt(v_b) + eps)

    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 + 4L * d * 256 * K + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *v = w + (long)d * 256;
    float bias = *(const float *)(v + (long)d * 256 * K);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int kk = 0; kk < K; kk++) v_sum[kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            linear += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) v_sum[kk] += vj[kk];
        }

        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            const float *vj = v + ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) inter += vj[kk] * (v_sum[kk] - vj[kk]);
        }
        inter *= 0.5f;

        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(v_sum);
    return 0;
}
```