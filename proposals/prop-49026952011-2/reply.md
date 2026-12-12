```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong categorical interactions (e.g., education×occupation, marital-status×relationship); FM models all pairwise interactions with O(k·d) parameters (d=8 embeddings), adding non-linearity missing in label-linear while staying far cheaper than GBDT/MLP. If dev accuracy < 0.855 (not beating linear's 0.8524) or Ir/item > 1500 (not cost-effective vs linear's 719), the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

D_FM = 8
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
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        dims.append(E.shape[1])

    k = sum(dims)
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n = Z.shape[0]

    w = rng.normal(0, 0.01, k).astype(np.float32)
    V = rng.normal(0, 0.01, (k, D_FM)).astype(np.float32)

    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            b = z.shape[0]

            linear = z @ w
            zV = z @ V
            z2 = z * z
            V2 = V * V
            inter = 0.5 * np.sum(zV * zV - z2 @ V2, axis=1)
            logits = linear + inter

            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (p - yy).astype(np.float32)

            grad_w = z.T @ grad_logits + L2 * w
            g = grad_logits[:, None]
            grad_V = z.T @ (g * zV) - z2.T @ (g * V2) + L2 * V

            t += 1
            for param, grad, m, v in [(w, grad_w, mw, vw), (V, grad_V, mV, vV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", 0x464D3131, X.shape[1], k, D_FM, C)
    out += struct.pack("<14B", *dims)
    out += b"\x00\x00"
    for E in enc:
        out += E.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()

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
    if (nw < 36) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], D_FM = hd[3], C = hd[4];
    if (d != 14 || C != 2 || D_FM < 1 || D_FM > 32 || k < 1 || k > 1024) {
        fprintf(stderr, "bad header\n"); return 3;
    }

    unsigned char *dims = wb + 20;
    int offsets[14];
    int dim_sum = 0;
    for (int j = 0; j < d; j++) {
        offsets[j] = dim_sum;
        dim_sum += dims[j];
    }
    if (dim_sum != k) { fprintf(stderr, "dim mismatch\n"); return 3; }

    const float *enc_base = (const float *)(wb + 36);
    const float *w = enc_base + 256L * k;
    const float *V = w + k;

    long expected = 36 + 4L * (256L * k + k + (long)k * D_FM);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * k);
    float *z2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        int z_idx = 0;
        for (int j = 0; j < d; j++) {
            int dim = dims[j];
            const float *src = enc_base + 256L * offsets[j] + (long)xi[j] * dim;
            memcpy(z + z_idx, src, dim * sizeof(float));
            z_idx += dim;
        }

        float linear = 0.0f;
        for (int idx = 0; idx < k; idx++) {
            linear += z[idx] * w[idx];
            z2[idx] = z[idx] * z[idx];
        }

        float inter = 0.0f;
        for (int f = 0; f < D_FM; f++) {
            float dot = 0.0f, dot2 = 0.0f;
            const float *Vf = V + (long)f * k;
            for (int idx = 0; idx < k; idx++) {
                float v = Vf[idx];
                dot += z[idx] * v;
                dot2 += z2[idx] * (v * v);
            }
            inter += 0.5f * (dot * dot - dot2);
        }

        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    return 0;
}
```