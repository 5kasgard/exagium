```hypothesis
We propose label-fm: a factorization machine with 4 factors (K=4) trained via Adam on logistic loss. FMs model all pairwise interactions through low-rank embeddings, which is ideal for tabular data where interactions (e.g., education × occupation) strongly predict income. The model adds only ~10k parameters over linear, keeping inference fast. If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2325 Ir/item (label-mlp16), the hypothesis fails.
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
    types = card["input"]["types"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    encoders = []
    D = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            std_vals = ((np.arange(256) - mu) / sd).astype(np.float32)
            encoders.append(('ordinal', D, 1, std_vals))
            D += 1
        else:
            vals = np.unique(X[:, j])
            map_arr = np.full(256, -1, dtype=np.int32)
            map_arr[vals] = np.arange(len(vals))
            encoders.append(('categorical', D, len(vals), map_arr))
            D += len(vals)

    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j, enc in enumerate(encoders):
        typ, off, card, param = enc
        if typ == 'ordinal':
            Z[:, off] = param[X[:, j]]
        else:
            idx = param[X[:, j]]
            Z[np.arange(n), off + idx] = 1.0

    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = rng.normal(0, 0.01, (D, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]

            linear = w0 + z @ w
            embed_sum = z @ V
            embed_sq_sum = (z**2) @ (V**2)
            interaction = 0.5 * np.sum(embed_sum**2 - embed_sq_sum, axis=1)
            logits = linear + interaction

            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (p - yy).astype(np.float32)

            grad_w0 = np.mean(grad_logits)
            grad_w = (z.T @ grad_logits) / BATCH + L2 * w
            grad_V = np.zeros_like(V)
            for f in range(K):
                term = embed_sum[:, f:f+1] - z * V[None, :, f]
                grad_V[:, f] = (z.T @ (grad_logits[:, None] * term)) / BATCH + L2 * V[:, f]

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0**2
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w**2
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V**2
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    tables = []
    for typ, off, card, param in encoders:
        table = np.zeros((256, 1 + 2*K), dtype=np.float32)
        if typ == 'ordinal':
            std_vals = param
            for b in range(256):
                x = std_vals[b]
                table[b, 0] = w[off] * x
                for f in range(K):
                    Vf = V[off, f]
                    table[b, 1 + f] = Vf * x
                    table[b, 1 + K + f] = Vf * Vf * x * x
        else:
            map_arr = param
            for b in range(256):
                idx = map_arr[b]
                if idx >= 0:
                    table[b, 0] = w[off + idx]
                    for f in range(K):
                        Vf = V[off + idx, f]
                        table[b, 1 + f] = Vf
                        table[b, 1 + K + f] = Vf * Vf
        tables.append(table)

    out = struct.pack("<4I f", 0x464D31, d, K, C, w0)
    for table in tables:
        out += table.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 4) { fprintf(stderr, "unexpected header\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    float *tables = ptr;
    long expected = 20 + (long)d * 256 * (1 + 2*K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        float embed_sum[4] = {0};
        float embed_sq_sum[4] = {0};
        for (int j = 0; j < d; j++) {
            const float *table = tables + (long)j * 256 * (1 + 2*K);
            const float *row = table + xi[j] * (1 + 2*K);
            linear += row[0];
            for (int f = 0; f < K; f++) {
                embed_sum[f] += row[1 + f];
                embed_sq_sum[f] += row[1 + K + f];
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += embed_sum[f] * embed_sum[f] - embed_sq_sum[f];
        }
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```