```hypothesis
Family: label-fm (factorization machine with rank-4 pairwise interactions).
Why: Adult has strong feature interactions (e.g., education×occupation, marital×sex) that linear models miss. FM captures all pairwise interactions via low-rank factorization, adding only ~14k parameters. Inference is O(d·k) = 56 multiply-adds per item, far cheaper than MLP or GBDT.
Failure mode: If interactions are negligible or rank-4 is insufficient, accuracy matches linear at higher training cost; dev accuracy ≤ 0.852 would show no gain.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 30
K = 4  # factorization rank

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n, d = X.shape
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    t = 0

    indices = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start + BATCH]
            Xb = X[idx]
            yb = y[idx]
            b = len(idx)

            linear = np.full(b, w0, dtype=np.float32)
            sum_v = np.zeros((b, K), dtype=np.float32)
            sum_v_sq = np.zeros((b, K), dtype=np.float32)
            v_vals = np.zeros((d, b, K), dtype=np.float32)

            for j in range(d):
                vals = Xb[:, j]
                linear += w[j, vals]
                vj = v[j, vals, :]
                v_vals[j] = vj
                sum_v += vj
                sum_v_sq += vj * vj

            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            g = p - yb

            gw0 = np.mean(g)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            for j in range(d):
                vals = Xb[:, j]
                np.add.at(gw[j], vals, g)
                for l in range(K):
                    grad = g * (sum_v[:, l] - v_vals[j, :, l])
                    np.add.at(gv[j, :, l], vals, grad)

            gw += L2 * w
            gv += L2 * v

            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            m_w0_hat = m_w0 / (1 - 0.9 ** t)
            v_w0_hat = v_w0 / (1 - 0.999 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + 1e-8)

            # w
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)

            # v
            m_v = 0.9 * m_v + 0.1 * gv
            v_v = 0.999 * v_v + 0.001 * gv * gv
            m_v_hat = m_v / (1 - 0.9 ** t)
            v_v_hat = v_v / (1 - 0.999 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + 1e-8)

    magic = 0x464D31  # "FM1"
    C = 1
    out = struct.pack("<4i", magic, d, K, C)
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1) { fprintf(stderr, "only binary classification supported\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = ptr[0];
    float *w = ptr + 1;
    float *v = ptr + 1 + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v_sq = malloc(K * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            linear += w[(long)j * 256 + val];
            float *vj = v + ((long)j * 256 + val) * K;
            for (int l = 0; l < K; l++) {
                float vval = vj[l];
                sum_v[l] += vval;
                sum_v_sq[l] += vval * vval;
            }
        }
        float interaction = 0.0f;
        for (int l = 0; l < K; l++) {
            interaction += sum_v[l] * sum_v[l] - sum_v_sq[l];
        }
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(sum_v);
    free(sum_v_sq);
    return 0;
}
```