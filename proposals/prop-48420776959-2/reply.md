```hypothesis
Family: label-fm (factorization machine with binary logistic loss).
Why: Adult has 14 categorical/ordinal features; FM captures pairwise interactions efficiently with low-rank latent vectors (K=4), adding only ~18K parameters. It is faster than MLP/GBDT and more expressive than linear.
Failure mode: If interactions are negligible or noise dominates, FM may overfit and not beat linear; dev accuracy <= label-linear would show it doesn't help.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
K = 4
LR = 0.01
BATCH = 64
EPOCHS = 20
SEED = 1
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(idx)

            # Gather linear weights and latent vectors for each feature
            lin_sum = np.zeros(B, dtype=np.float32)
            S = np.zeros((B, K), dtype=np.float32)
            Q = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                lin_sum += linear[j, vals]
                lat_j = latent[j, vals]
                S += lat_j
                Q += lat_j * lat_j

            interaction = 0.5 * np.sum(S * S - Q, axis=1)
            score = bias + lin_sum + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            grad = p - yb

            # Gradients
            g_bias = np.mean(grad)
            g_lin = np.zeros_like(linear)
            g_lat = np.zeros_like(latent)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad)
                lat_j = latent[j, vals]
                diff = grad[:, np.newaxis] * (S - lat_j)
                np.add.at(g_lat[j], vals, diff)

            t += 1
            # Adam update
            m_bias = BETA1 * m_bias + (1 - BETA1) * g_bias
            v_bias = BETA2 * v_bias + (1 - BETA2) * g_bias * g_bias
            m_hat = m_bias / (1 - BETA1 ** t)
            v_hat = v_bias / (1 - BETA2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            m_lin = BETA1 * m_lin + (1 - BETA1) * g_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * g_lin * g_lin
            m_hat_lin = m_lin / (1 - BETA1 ** t)
            v_hat_lin = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + EPS)

            m_lat = BETA1 * m_lat + (1 - BETA1) * g_lat
            v_lat = BETA2 * v_lat + (1 - BETA2) * g_lat * g_lat
            m_hat_lat = m_lat / (1 - BETA1 ** t)
            v_hat_lat = v_lat / (1 - BETA2 ** t)
            latent -= LR * m_hat_lat / (np.sqrt(v_hat_lat) + EPS)

    # Write weights
    MAGIC = 0x464D31  # "FM1"
    out = struct.pack("<3i", MAGIC, d, K)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype(np.float32).tobytes()
    out += latent.astype(np.float32).tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d <= 0 || d > 256 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (1 + (long)d * 256 * (1 + K));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *bias = (float *)(wb + 12);
    float *linear = bias + 1;
    float *latent = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = *bias;
        for (int kk = 0; kk < K; kk++) { sum_vec[kk] = 0.0f; sum_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            long idx = (long)j * 256 + v;
            score += linear[idx];
            float *lat = latent + idx * K;
            for (int kk = 0; kk < K; kk++) {
                float val = lat[kk];
                sum_vec[kk] += val;
                sum_sq[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += sum_vec[kk] * sum_vec[kk] - sum_sq[kk];
        }
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```