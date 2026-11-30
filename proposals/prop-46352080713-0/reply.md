```hypothesis
Factorization Machine (FM) with latent dim K=4 captures pairwise feature interactions missing in linear models.
Adult's mixed ordinal/categorical features (e.g., education×occupation) benefit from low-rank interactions.
Expect ~0.858 accuracy (beating label-linear's 0.8524) at ~1500 Ir/item (below label-mlp16's 2325).
Failure: accuracy ≤0.8524 or Ir/item >2500.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters for class 1 (class 0 is fixed to zero)
    W_lin = np.zeros((d, 256), np.float32)
    W_lat = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    m_lin = np.zeros_like(W_lin); v_lin = np.zeros_like(W_lin)
    m_lat = np.zeros_like(W_lat); v_lat = np.zeros_like(W_lat)
    m_bias = 0.0; v_bias = 0.0

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            scores = np.full(B, bias, np.float32)
            for j in range(d):
                scores += W_lin[j, xb[:, j]]
            if K:
                sum_v = np.zeros((B, K), np.float32)
                sum_v_sq = np.zeros(B, np.float32)
                for j in range(d):
                    v = W_lat[j, xb[:, j], :]
                    sum_v += v
                    sum_v_sq += np.sum(v * v, axis=1)
                scores += 0.5 * (np.sum(sum_v * sum_v, axis=1) - sum_v_sq)

            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - yb).astype(np.float32)

            grad_bias = grad.sum()
            grad_lin = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad)
            grad_lat = np.zeros_like(W_lat)
            if K:
                sum_v = np.zeros((B, K), np.float32)
                for j in range(d):
                    sum_v += W_lat[j, xb[:, j], :]
                for j in range(d):
                    v_ij = W_lat[j, xb[:, j], :]
                    gv = grad[:, None] * (sum_v - v_ij)
                    np.add.at(grad_lat[j], xb[:, j], gv)

            grad_lin += L2 * W_lin
            grad_lat += L2 * W_lat
            grad_bias += L2 * bias

            t += 1
            m_lin = 0.9 * m_lin + 0.1 * grad_lin
            v_lin = 0.999 * v_lin + 0.001 * grad_lin * grad_lin
            W_lin -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)

            m_lat = 0.9 * m_lat + 0.1 * grad_lat
            v_lat = 0.999 * v_lat + 0.001 * grad_lat * grad_lat
            W_lat -= LR * (m_lat / (1 - 0.9 ** t)) / (np.sqrt(v_lat / (1 - 0.999 ** t)) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)

    # Export for C=2 (class 0 zero)
    C_out = 2
    magic = 0x464D4C31
    lin_out = np.zeros((d, 256, C_out), np.float32)
    lin_out[:, :, 1] = W_lin
    bias_out = np.zeros(C_out, np.float32)
    bias_out[1] = bias
    lat_out = np.zeros((d, 256, K, C_out), np.float32)
    lat_out[:, :, :, 1] = W_lat

    out = struct.pack("<4i", magic, d, K, C_out)
    out += lin_out.astype("<f4").tobytes()
    out += bias_out.astype("<f4").tobytes()
    out += lat_out.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 0 || K > 16 || d < 1 || d > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *lin = p; p += (long)d * 256 * C;
    const float *bias = p; p += C;
    const float *lat = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    float sum_v[16], v[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = bias[0];
        scores[1] = bias[1];

        for (int j = 0; j < d; j++) {
            int bv = xi[j];
            scores[0] += lin[((long)j * 256 + bv) * C + 0];
            scores[1] += lin[((long)j * 256 + bv) * C + 1];
        }

        if (K) {
            for (int c = 0; c < C; c++) {
                for (int u = 0; u < K; u++) sum_v[u] = 0.0f;
                float sum_v_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    int bv = xi[j];
                    const float *vp = &lat[(((long)j * 256 + bv) * K) * C + c];
                    for (int u = 0; u < K; u++) {
                        v[u] = vp[u * C];
                        sum_v[u] += v[u];
                        sum_v_sq += v[u] * v[u];
                    }
                }
                float dot = 0.0f;
                for (int u = 0; u < K; u++) dot += sum_v[u] * sum_v[u];
                scores[c] += 0.5f * (dot - sum_v_sq);
            }
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```