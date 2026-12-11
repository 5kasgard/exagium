```hypothesis
Factorization Machine (FM) with small latent dimension (K=4) captures pairwise feature interactions critical for tabular data (e.g., education×occupation for income) while being faster than linear models. Input bytes are already quantized/category indices, so each (feature,value) pair gets a weight and K-dim embedding. Inference computes w0 + Σw_j + ½(||Σv_j||² - Σ||v_j||²) in O(d²K) ≈ 400 FLOPs (d=14), beating label-linear's ~800 FLOPs. Fixed hyperparams (Adam, lr=0.03, L2=1e-4, 20 epochs, seed=1) ensure determinism. If dev accuracy ≤0.8524, pairwise interactions alone are insufficient or optimization fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED, K, LR, L2, BATCH, EPOCHS = 1, 4, 0.03, 1e-4, 256, 20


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d, C = card["input"]["bytes"], card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X[idx], y[idx]
            bs = len(yi)

            sum_v = np.zeros((bs, K), np.float32)
            for j in range(d):
                sum_v += v[j, xi[:, j]]

            scores = w0 + np.sum(w[np.arange(d)[:, None], xi.T], axis=0).astype(np.float32)
            scores += 0.5 * (np.sum(sum_v * sum_v, axis=1) -
                             np.sum(v[np.arange(d)[:, None], xi.T] ** 2, axis=(0, 2)))

            p = 1.0 / (1.0 + np.exp(-scores))
            g = p - yi

            gw0 = g.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            for j in range(d):
                vals = xi[:, j]
                np.add.at(gw[j], vals, g)
                for kk in range(K):
                    np.add.at(gv[j, :, kk], vals, g * (sum_v[:, kk] - v[j, vals, kk]))

            gw /= bs; gv /= bs
            gw += L2 * w; gv += L2 * v

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = *ptr++;
    float *w = ptr; ptr += d * 256;
    float *v = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int kk = 0; kk < K; kk++) sum_v[kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += w[j * 256 + val];
            float *vp = v + (j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) sum_v[kk] += vp[kk];
        }

        float sum_sq = 0.0f, sum_vj_sq = 0.0f;
        for (int kk = 0; kk < K; kk++) sum_sq += sum_v[kk] * sum_v[kk];
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            float *vp = v + (j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) sum_vj_sq += vp[kk] * vp[kk];
        }
        score += 0.5f * (sum_sq - sum_vj_sq);

        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```