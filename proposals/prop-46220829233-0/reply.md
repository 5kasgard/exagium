```hypothesis
Family: label-fm (Factorization Machine with K=8 latent dimensions).
Why: Adult income prediction benefits from feature interactions (e.g., education × occupation). Linear models miss these; FMs capture pairwise interactions via low-rank dot products, adding only O(d·K) parameters and inference cost. With ordinal z-scoring and categorical one-hot preserved, the model stays compact and deterministic.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or CPU cost per item exceeds label-linear by >2×, the hypothesis is falsified.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    n = X_bytes.shape[0]

    z_scores = []
    is_ordinal = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X_bytes[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            zs = (np.arange(256) - mu) / sd
            z_scores.append(zs.astype(np.float32))
            is_ordinal.append(True)
        else:
            z_scores.append(None)
            is_ordinal.append(False)

    rng = np.random.default_rng(SEED)
    bias = 0.0
    w = []
    v = []
    for j in range(d):
        if is_ordinal[j]:
            w.append(rng.normal(0, 0.01))
            v.append(rng.normal(0, 0.01, size=K))
        else:
            w.append(rng.normal(0, 0.01, size=256))
            v.append(rng.normal(0, 0.01, size=(256, K)))

    m_bias, v_bias = 0.0, 0.0
    m_w = []; v_w = []; m_v = []; v_v = []
    for j in range(d):
        if is_ordinal[j]:
            m_w.append(0.0); v_w.append(0.0)
            m_v.append(np.zeros(K)); v_v.append(np.zeros(K))
        else:
            m_w.append(np.zeros(256)); v_w.append(np.zeros(256))
            m_v.append(np.zeros((256, K))); v_v.append(np.zeros((256, K)))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]
            yb = y[idx]
            B = len(yb)

            linear = np.full(B, bias, dtype=np.float32)
            sum_f = np.zeros((B, K), dtype=np.float32)
            sum_sq_f = np.zeros((B, K), dtype=np.float32)

            for j in range(d):
                col_vals = xb[:, j]
                if is_ordinal[j]:
                    zs = z_scores[j][col_vals]
                    linear += zs * w[j]
                    lat = zs[:, None] * v[j]
                else:
                    linear += w[j][col_vals]
                    lat = v[j][col_vals]
                sum_f += lat
                sum_sq_f += lat * lat

            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)
            logit = linear + interaction
            sigmoid = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = sigmoid - yb

            grad_bias = np.mean(grad_logit)
            grad_linear = grad_logit

            grad_w = [np.zeros_like(w[j]) for j in range(d)]
            grad_v = [np.zeros_like(v[j]) for j in range(d)]

            for j in range(d):
                col_vals = xb[:, j]
                if is_ordinal[j]:
                    zs = z_scores[j][col_vals]
                    grad_w[j] = np.sum(grad_linear * zs)
                else:
                    np.add.at(grad_w[j], col_vals, grad_linear)

            for j in range(d):
                col_vals = xb[:, j]
                if is_ordinal[j]:
                    zs = z_scores[j][col_vals]
                    lat_j = zs[:, None] * v[j]
                    diff = (sum_f - lat_j) * grad_logit[:, None]
                    grad_v[j] = np.sum(diff * zs[:, None], axis=0)
                else:
                    lat_j = v[j][col_vals]
                    diff = (sum_f - lat_j) * grad_logit[:, None]
                    np.add.at(grad_v[j], col_vals, diff)

            for j in range(d):
                if is_ordinal[j]:
                    grad_w[j] += L2 * w[j]
                    grad_v[j] += L2 * v[j]
                else:
                    grad_w[j] += L2 * w[j]
                    grad_v[j] += L2 * v[j]

            t += 1
            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            m_hat = m_bias / (1 - 0.9**t)
            v_hat = v_bias / (1 - 0.999**t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            for j in range(d):
                if is_ordinal[j]:
                    m_w[j] = 0.9 * m_w[j] + 0.1 * grad_w[j]
                    v_w[j] = 0.999 * v_w[j] + 0.001 * grad_w[j]**2
                    m_hat = m_w[j] / (1 - 0.9**t)
                    v_hat = v_w[j] / (1 - 0.999**t)
                    w[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

                    m_v[j] = 0.9 * m_v[j] + 0.1 * grad_v[j]
                    v_v[j] = 0.999 * v_v[j] + 0.001 * grad_v[j]**2
                    m_hat = m_v[j] / (1 - 0.9**t)
                    v_hat = v_v[j] / (1 - 0.999**t)
                    v[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                else:
                    m_w[j] = 0.9 * m_w[j] + 0.1 * grad_w[j]
                    v_w[j] = 0.999 * v_w[j] + 0.001 * grad_w[j]**2
                    m_hat = m_w[j] / (1 - 0.9**t)
                    v_hat = v_w[j] / (1 - 0.999**t)
                    w[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

                    m_v[j] = 0.9 * m_v[j] + 0.1 * grad_v[j]
                    v_v[j] = 0.999 * v_v[j] + 0.001 * grad_v[j]**2
                    m_hat = m_v[j] / (1 - 0.9**t)
                    v_hat = v_v[j] / (1 - 0.999**t)
                    v[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    linear_table = np.zeros((d, 256), dtype=np.float32)
    latent_table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        if is_ordinal[j]:
            zs = z_scores[j]
            linear_table[j] = zs * w[j]
            latent_table[j] = zs[:, None] * v[j]
        else:
            linear_table[j] = w[j]
            latent_table[j] = v[j]

    magic = 0x464D4C31
    C = card["classes"]
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(wb + 16);
    const float *linear_table = (const float *)(wb + 16 + 4);
    const float *latent_table = (const float *)(wb + 16 + 4 + (long)d * 256 * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(K * sizeof(float));
    float *sum_sq_f = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = *bias;
        for (int f = 0; f < K; f++) {
            sum_f[f] = 0.0f;
            sum_sq_f[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            linear_sum += linear_table[j * 256 + idx];
            const float *lat = latent_table + (j * 256 + idx) * K;
            for (int f = 0; f < K; f++) {
                float val = lat[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }
        float logit = linear_sum + interaction;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```