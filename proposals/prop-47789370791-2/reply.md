```hypothesis
Factorization Machines capture pairwise feature interactions via low-rank latent vectors, which are crucial for tabular data like Adult where combinations (e.g., education×occupation, marital-status×sex) strongly predict income. With only 8 latent dimensions, the model adds ~100KB weights and ~14×8 FLOPs/item over linear, staying extremely fast. If dev accuracy does not exceed label-linear (0.8524), it indicates interactions are either linearly separable or too noisy for this sample size.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 100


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
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k_total = Z.shape
    w0 = np.float32(0.0)
    w_lin = np.zeros(k_total, np.float32)
    V = (rng.normal(0, 0.01, (k_total, K)).astype(np.float32))
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w_lin), np.zeros_like(w_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)
            linear_part = w0 + z @ w_lin
            zV = z @ V
            zV2 = z @ (V * V)
            interaction = 0.5 * np.sum(zV * zV - zV2, axis=1)
            logits = linear_part + interaction
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (probs - yy) / bsz
            grad_w0 = np.sum(grad_logits)
            grad_w_lin = z.T @ grad_logits + L2 * w_lin
            zV_weighted = grad_logits[:, None] * zV
            grad_V = z.T @ zV_weighted
            z2 = z * z
            sum_z2g = z2.T @ grad_logits
            grad_V -= V * sum_z2g[:, None]
            grad_V += L2 * V
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            m_w = beta1 * m_w + (1 - beta1) * grad_w_lin
            v_w = beta2 * v_w + (1 - beta2) * grad_w_lin * grad_w_lin
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w_lin -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)
    linear_table = []
    latent_table = []
    off = 0
    for E in enc:
        lin = (E.astype(np.float32) @ w_lin[off:off + E.shape[1]]).astype(np.float32)
        lat = (E.astype(np.float32) @ V[off:off + E.shape[1]]).astype(np.float32)
        linear_table.append(lin)
        latent_table.append(lat)
        off += E.shape[1]
    d = X.shape[1]
    magic = 0x464D3132
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    for lin in linear_table:
        out += lin.astype("<f4").tobytes()
    for lat in latent_table:
        out += lat.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d != 14) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + (long)d * 256 * 4 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *linear_table = p; p += (long)d * 256;
    const float *latent_table = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = calloc(K, sizeof(float));
    float *sum_V2 = calloc(K, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = w0;
        memset(sum_V, 0, K * sizeof(float));
        memset(sum_V2, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lin_row = linear_table + (long)j * 256;
            const float *lat_row = latent_table + (long)j * 256 * K;
            linear_sum += lin_row[v];
            const float *lat_v = lat_row + (long)v * K;
            for (int f = 0; f < K; f++) {
                float val = lat_v[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);
        }
        float score = linear_sum + interaction;
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_V);
    free(sum_V2);
    return 0;
}
```