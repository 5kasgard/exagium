```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions. Adult has many categorical features where interactions (e.g., education × occupation) are known to be predictive. A linear model cannot capture these; FM adds a factorized interaction term with O(d·k) parameters and inference cost. With k=8 it should beat label-linear (0.8524) on dev accuracy while keeping inference fast. If it fails to exceed label-linear, it suggests interactions are not sufficiently learnable with this data size or the chosen latent dimension is too small.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_raw.shape
    C = card["classes"]
    assert C == 2

    enc_info = []
    feature_count = 0
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            col = X_raw[:, j].astype(np.float64)
            mu, sd = col.mean(), col.std() or 1.0
            enc_info.append({"type": "ordinal", "mu": mu, "sd": sd, "feature_idx": feature_count})
            feature_count += 1
        else:
            vals = np.unique(X_raw[:, j])
            cat_to_idx = {v: i for i, v in enumerate(vals)}
            enc_info.append({"type": "categorical", "vals": vals, "cat_to_idx": cat_to_idx, "base_idx": feature_count})
            feature_count += len(vals)

    D = feature_count
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        info = enc_info[j]
        if info["type"] == "ordinal":
            idx = info["feature_idx"]
            Z[:, idx] = (X_raw[:, j].astype(np.float32) - info["mu"]) / info["sd"]
        else:
            base = info["base_idx"]
            cat_to_idx = info["cat_to_idx"]
            for c, fidx in cat_to_idx.items():
                mask = (X_raw[:, j] == c)
                Z[mask, base + fidx] = 1.0

    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = rng.normal(0, 0.01, size=(D, K)).astype(np.float32)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            B = len(yy)

            linear = w0 + z @ w
            zV = z @ V
            z2 = z * z
            V2 = V * V
            z2V2 = z2 @ V2
            interaction = 0.5 * np.sum(zV * zV - z2V2, axis=1)
            logits = linear + interaction

            preds = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (preds - yy).astype(np.float32)

            grad_w0 = np.mean(grad_logits)
            grad_w = (z.T @ grad_logits) / B + L2 * w
            grad_V = (z.T @ (grad_logits[:, None] * zV)) / B - (z2.T @ (grad_logits[:, None] * V)) / B + L2 * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    linear_table = np.zeros((d, 256), dtype=np.float32)
    latent_table = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        info = enc_info[j]
        if info["type"] == "ordinal":
            idx = info["feature_idx"]
            mu, sd = info["mu"], info["sd"]
            w_j = w[idx]
            v_j = V[idx]
            for b in range(256):
                z_val = (b - mu) / sd
                linear_table[j, b] = w_j * z_val
                latent_table[j, b] = v_j * z_val
        else:
            base = info["base_idx"]
            cat_to_idx = info["cat_to_idx"]
            for b in range(256):
                if b in cat_to_idx:
                    fidx = cat_to_idx[b]
                    linear_table[j, b] = w[base + fidx]
                    latent_table[j, b] = V[base + fidx]
                else:
                    linear_table[j, b] = 0.0
                    latent_table[j, b] = 0.0

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *linear_table = p; p += (long)d * 256;
    const float *latent_table = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *latent_sum = calloc(K, sizeof(float));
    float *latent_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = w0;
        memset(latent_sum, 0, K * sizeof(float));
        memset(latent_sq_sum, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            linear_sum += linear_table[(long)j * 256 + b];
            const float *lat = latent_table + ((long)j * 256 + b) * K;
            for (int f = 0; f < K; f++) {
                float l = lat[f];
                latent_sum[f] += l;
                latent_sq_sum[f] += l * l;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = latent_sum[f];
            interaction += 0.5f * (s * s - latent_sq_sum[f]);
        }
        float score = linear_sum + interaction;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```