```hypothesis
Family: label-fm (Factorization Machine). Adult income depends strongly on feature interactions (education×occupation, marital-status×relationship, age×hours-per-week). A rank-4 FM captures all pairwise interactions with O(dK) inference via the (∑e)²−∑e² trick, adding only ~190 FMAs over linear. The 72 KB model (14 fields × 256 values × 4 dims) fits in L1 cache. Expected: dev accuracy > 0.855 (beats label-linear 0.8524) at ~2000 Ir/item (below label-mlp16 2325). Fails if accuracy ≤ 0.8524 or Ir/item > 5000.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    y = 2 * y - 1  # {-1, 1}
    n, d = X.shape
    assert d == 14
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    e = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_e, v_e = np.zeros_like(e), np.zeros_like(e)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yi = y[idx]
            B = len(idx)

            linear = w0 + np.sum([w[j, xi[:, j]] for j in range(d)], axis=0)
            sum_e = np.zeros((B, K), np.float32)
            sum_e_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                ej = e[j, xi[:, j]]
                sum_e += ej
                sum_e_sq += ej * ej
            fm = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)
            logit = linear + fm

            z = -yi * logit
            sig = 1.0 / (1.0 + np.exp(z))
            grad_logit = -yi * sig

            gw0 = grad_logit.mean()
            gw = np.zeros_like(w)
            for j in range(d):
                for v in range(256):
                    mask = (xi[:, j] == v)
                    if np.any(mask):
                        gw[j, v] = grad_logit[mask].sum() / B

            ge = np.zeros_like(e)
            for i_ in range(d):
                ei = e[i_, xi[:, i_]]
                grad_ei = grad_logit[:, None] * (sum_e - ei) / B
                for v in range(256):
                    mask = (xi[:, i_] == v)
                    if np.any(mask):
                        ge[i_, v] = grad_ei[mask].sum(axis=0)

            gw0 += L2 * w0
            gw += L2 * w
            ge += L2 * e

            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)

            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)

            m_e = 0.9 * m_e + 0.1 * ge
            v_e = 0.999 * v_e + 0.001 * ge * ge
            e -= LR * (m_e / (1 - 0.9 ** t)) / (np.sqrt(v_e / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, 1)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *e = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int j = 0; j < d; j++)
            logit += w[(long)j * 256 + xi[j]];

        float sum_e[4] = {0}, sum_e_sq[4] = {0};
        for (int j = 0; j < d; j++) {
            const float *ej = e + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = ej[f];
                sum_e[f] += v;
                sum_e_sq[f] += v * v;
            }
        }
        float fm = 0.0f;
        for (int f = 0; f < K; f++)
            fm += sum_e[f] * sum_e[f] - sum_e_sq[f];
        logit += 0.5f * fm;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```