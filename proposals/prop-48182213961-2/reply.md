```hypothesis
The label-fm family implements a factorization machine: each feature value gets a linear weight and a K-dimensional embedding; pairwise interactions are captured via the dot product of summed embeddings. This models feature combinations (e.g., education × occupation) known to matter in the Adult dataset. With K=4 the inference cost is only ~d·K extra operations, so it should surpass label-linear accuracy while remaining fast. Failure to beat label-linear would indicate interactions are not learnable or K=4 is insufficient.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen via tuning split)
SEED = 1
K = 4           # embedding dimension
LR = 0.01       # learning rate
L2 = 1e-4       # L2 regularization
BATCH = 64
EPOCHS = 30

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = 0.0
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            linear_sum = np.zeros(B, dtype=np.float32)
            S = np.zeros((B, K), dtype=np.float32)
            sum_sq = np.zeros(B, dtype=np.float32)
            for j in range(d):
                w_j = w[j, xb[:, j]]
                linear_sum += w_j
                v_j = v[j, xb[:, j]]
                S += v_j
                sum_sq += np.sum(v_j * v_j, axis=1)
            S_dot_S = np.sum(S * S, axis=1)
            interaction = 0.5 * (S_dot_S - sum_sq)
            logit = bias + linear_sum + interaction

            p = 1.0 / (1.0 + np.exp(-logit))
            g = p - yb.astype(np.float32)

            db = np.mean(g)
            dw = np.zeros_like(w)
            dv = np.zeros_like(v)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(dw[j], vals, g)
                v_j = v[j, vals]
                diff = S - v_j
                grad_v = g[:, None] * diff
                np.add.at(dv[j], vals, grad_v)

            dw /= B
            dv /= B
            dw += L2 * w
            dv += L2 * v

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * db
            v_bias = beta2 * v_bias + (1 - beta2) * (db * db)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * (dw * dw)
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)

            m_v = beta1 * m_v + (1 - beta1) * dv
            v_v = beta2 * v_v + (1 - beta2) * (dv * dv)
            m_hat_v = m_v / (1 - beta1 ** t)
            v_hat_v = v_v / (1 - beta2 ** t)
            v -= LR * m_hat_v / (np.sqrt(v_hat_v) + eps)

    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, 2)
    out = header
    out += struct.pack("<f", bias)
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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1];
    int K = hd[2];
    int C = hd[3];
    if (d != 14 || K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad weights: invalid dimensions\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch\n"); return 3; }

    const float *bias = (const float *)(wb + 16);
    const float *w = (const float *)(wb + 20);
    const float *v = (const float *)(wb + 20 + 4L * d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = (float *)malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = 0.0f;
        for (int kk = 0; kk < K; kk++) S[kk] = 0.0f;
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear_sum += w[j * 256 + val];
            const float *v_j = v + (j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float v_val = v_j[kk];
                S[kk] += v_val;
                sum_sq += v_val * v_val;
            }
        }
        float S_dot_S = 0.0f;
        for (int kk = 0; kk < K; kk++) S_dot_S += S[kk] * S[kk];
        float interaction = 0.5f * (S_dot_S - sum_sq);
        float logit = *bias + linear_sum + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(S);
    return 0;
}
```