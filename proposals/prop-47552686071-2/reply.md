```hypothesis
Family: label-fm (factorization machine with 8-dimensional embeddings).
Why: Adult has mixed ordinal/categorical features; pairwise interactions capture non-linearities missed by linear models.
FM adds only O(d*K) params per category (d=14, K=8) and computes interactions in O(d*K) time, keeping inference fast.
If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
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
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = np.float32(0.0)
    linear = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    emb = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            lin_out = bias + np.sum(linear[np.arange(d), x_batch.T], axis=0)
            emb_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j, x_batch[:, j]]
            emb_sq_sum = np.zeros(B, dtype=np.float32)
            for j in range(d):
                emb_sq_sum += np.sum(emb[j, x_batch[:, j]] ** 2, axis=1)
            interaction = 0.5 * (np.sum(emb_sum ** 2, axis=1) - emb_sq_sum)
            logits = lin_out + interaction

            sig = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = sig - y_batch

            g_bias = np.mean(grad_logits)
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], x_batch[:, j], grad_logits)
            g_lin /= B

            g_emb = np.zeros_like(emb)
            for j in range(d):
                v_j = emb[j, x_batch[:, j]]
                diff = emb_sum - v_j
                grad_v = grad_logits[:, None] * diff
                for f in range(K):
                    np.add.at(g_emb[j, :, f], x_batch[:, j], grad_v[:, f])
            g_emb /= B

            g_bias += L2 * bias
            g_lin += L2 * linear
            g_emb += L2 * emb

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat_lin = m_lin / (1 - beta1 ** t)
            v_hat_lin = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    header = struct.pack("<4i", 0x464D3130, d, K, C)
    out = bytearray(header)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (1L + d * 256L + d * 256L * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *params = (const float *)(hd + 4);
    float bias = params[0];
    const float *linear = params + 1;
    const float *emb = linear + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin_sum = bias;
        for (int j = 0; j < d; j++) {
            lin_sum += linear[j * 256 + xi[j]];
        }
        float sum_emb[8] = {0};
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float w = e[f];
                sum_emb[f] += w;
                sum_sq += w * w;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            inter += sum_emb[f] * sum_emb[f];
        }
        inter = 0.5f * (inter - sum_sq);
        float score = lin_sum + inter;
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```