```hypothesis
Factorization Machines (FM) capture pairwise feature interactions critical for tabular data (e.g., education×occupation, marital×sex) with O(k·d) parameters. On Adult's mixed ordinal/categorical features, a latent dimension k=8 adds only ~1K params over linear, should beat label-linear (0.8524) and approach MLP (0.8591) at similar latency. Failure: dev accuracy ≤0.8524 or latency >2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Build field mappings
    field_type = []          # 0=ordinal, 1=categorical
    field_size = []          # 1 for ordinal, num_vals for categorical (including unseen)
    field_offset = []        # offset into linear/latent arrays
    ordinal_mean = np.zeros(d, np.float32)
    ordinal_std = np.ones(d, np.float32)
    cat_maps = []            # for each field, dict value->idx or None

    total_vals = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            field_type.append(0)
            field_size.append(1)
            field_offset.append(total_vals)
            total_vals += 1
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std()
            ordinal_mean[j] = mu if sd > 0 else 0.0
            ordinal_std[j] = sd if sd > 0 else 1.0
            cat_maps.append(None)
        else:
            field_type.append(1)
            vals = np.unique(X[:, j])
            mapping = {int(v): i for i, v in enumerate(vals)}
            unseen_idx = len(vals)
            mapping[255] = unseen_idx  # unseen token
            field_size.append(len(vals) + 1)
            field_offset.append(total_vals)
            total_vals += field_size[-1]
            cat_maps.append(mapping)

    # Initialize parameters
    w0 = np.float32(0.0)
    linear = np.zeros(total_vals, np.float32)
    latent = (rng.uniform(-1, 1, (total_vals, K)) * math.sqrt(6.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            logits = np.full(bs, w0, np.float32)
            s_vec = np.zeros((bs, K), np.float32)
            s2_vec = np.zeros((bs, K), np.float32)

            for j in range(d):
                off = field_offset[j]
                sz = field_size[j]
                if field_type[j] == 0:  # ordinal
                    val = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    logits += val * linear[off]
                    for f in range(K):
                        v = latent[off, f]
                        s_vec[:, f] += val * v
                        s2_vec[:, f] += val * val * v * v
                else:  # categorical
                    mapping = cat_maps[j]
                    # map each value
                    cat_idx = np.array([mapping.get(int(xb[i, j]), unseen_idx) for i in range(bs)], dtype=np.int32)
                    abs_idx = off + cat_idx
                    logits += linear[abs_idx]
                    for f in range(K):
                        v = latent[abs_idx, f]
                        s_vec[:, f] += v
                        s2_vec[:, f] += v * v

            interaction = 0.5 * np.sum(s_vec * s_vec - s2_vec, axis=1)
            logits += interaction

            # Binary logistic loss gradient
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yb).astype(np.float32)  # dL/dlogit

            # Backward
            gw0 = grad.mean()
            g_lin = np.zeros_like(linear)
            g_lat = np.zeros_like(latent)

            for j in range(d):
                off = field_offset[j]
                sz = field_size[j]
                if field_type[j] == 0:
                    val = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    g_lin[off] += (grad * val).sum()
                    for f in range(K):
                        v = latent[off, f]
                        g_lat[off, f] += (grad * val * (s_vec[:, f] - val * v)).sum()
                else:
                    mapping = cat_maps[j]
                    cat_idx = np.array([mapping.get(int(xb[i, j]), sz-1) for i in range(bs)], dtype=np.int32)
                    abs_idx = off + cat_idx
                    np.add.at(g_lin, abs_idx, grad)
                    for f in range(K):
                        v = latent[abs_idx, f]
                        np.add.at(g_lat[:, f], abs_idx, grad * (s_vec[:, f] - v))

            # L2 regularization
            g_lin += L2 * linear
            g_lat += L2 * latent

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            m_lat = beta1 * m_lat + (1 - beta1) * g_lat
            v_lat = beta2 * v_lat + (1 - beta2) * g_lat * g_lat
            m_lat_hat = m_lat / (1 - beta1 ** t)
            v_lat_hat = v_lat / (1 - beta2 ** t)
            latent -= LR * m_lat_hat / (np.sqrt(v_lat_hat) + eps)

    # Pack weights
    # magic "FM01" = 0x31304D46
    magic = 0x31304D46
    hdr = struct.pack("<4i", magic, d, K, C)
    hdr += struct.pack(f"<{d}i", *field_type)
    hdr += struct.pack(f"<{d}i", *field_offset)
    hdr += struct.pack(f"<{d}i", *field_size)
    hdr += struct.pack("<f", w0)
    hdr += ordinal_mean.astype("<f4").tobytes()
    hdr += ordinal_std.astype("<f4").tobytes()
    hdr += linear.astype("<f4").tobytes()
    hdr += latent.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(hdr)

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

    if (nw < 16 || hd[0] != 0x31304D46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    int *field_type = (int *)(hd + 4);
    int *field_offset = field_type + d;
    int *field_size = field_offset + d;
    float *fptr = (float *)(field_size + d);
    float w0 = *fptr++;
    float *mean = fptr; fptr += d;
    float *std = fptr; fptr += d;
    float *linear = fptr; fptr += field_offset[d-1] + field_size[d-1];
    float *latent = fptr;

    size_t expected = (size_t)(fptr - (float *)wb) * 4 + (size_t)(field_offset[d-1] + field_size[d-1]) * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(K * sizeof(float));
    float *s2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        memset(s, 0, K * sizeof(float));
        memset(s2, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int off = field_offset[j];
            int sz = field_size[j];
            if (field_type[j] == 0) { // ordinal
                float val = (xi[j] - mean[j]) / std[j];
                logit += val * linear[off];
                for (int f = 0; f < K; f++) {
                    float v = latent[off * K + f];
                    s[f] += val * v;
                    s2[f] += val * val * v * v;
                }
            } else { // categorical
                int c = xi[j];
                int idx = (c < sz - 1) ? c : (sz - 1); // unseen maps to last
                int abs = off + idx;
                logit += linear[abs];
                for (int f = 0; f < K; f++) {
                    float v = latent[abs * K + f];
                    s[f] += v;
                    s2[f] += v * v;
                }
            }
        }
        for (int f = 0; f < K; f++) logit += 0.5f * (s[f] * s[f] - s2[f]);

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```