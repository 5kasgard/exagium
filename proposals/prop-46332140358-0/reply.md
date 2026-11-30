```hypothesis
We propose a Factorization Machine (FM) family with latent dimension k=8. The Adult dataset mixes categorical and ordinal features where pairwise interactions (e.g., education × occupation) are known to be predictive. FMs capture all pairwise interactions via low-rank factorization, adding only O(d·k) parameters and inference cost. This should beat label-linear (0.8524) by modeling interactions while staying faster than label-mlp16 (0.8591) due to simpler arithmetic. If dev accuracy does not exceed 0.855, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored, categorical as one-hot. Trains FM with binary logistic loss.
Exports per-byte lookup tables: int32 magic 0x464D3131, d, k, C; float32 w0, T_lin[d][256], T_lat[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per feature
    enc = []
    enc_dim = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256, 1)
            enc.append(E)
            enc_dim.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            enc_dim.append(len(vals))

    # Full encoded matrix
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, D = Z.shape

    # Model parameters
    w0 = np.float32(0.0)
    w_lin = np.zeros(D, dtype=np.float32)
    V = (rng.uniform(-1, 1, (D, K)) * math.sqrt(6.0 / D)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w_lin), np.zeros_like(w_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    Z_sq = Z * Z
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, z_sq, yy = Z[idx], Z_sq[idx], y[idx]
            bsz = len(yy)

            # Forward
            linear = z @ w_lin
            interaction = np.zeros(bsz, dtype=np.float32)
            Zv = np.zeros((bsz, K), dtype=np.float32)
            for f in range(K):
                vf = V[:, f]
                zv = z @ vf
                Zv[:, f] = zv
                interaction += zv * zv - z_sq @ (vf * vf)
            interaction *= 0.5
            score = w0 + linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yy).astype(np.float32)  # (bsz,)

            # Gradients
            gw0 = g.mean()
            gw = (z.T @ g) / bsz + L2 * w_lin
            gV = np.zeros_like(V)
            for f in range(K):
                vf = V[:, f]
                zv = Zv[:, f]
                gV[:, f] = (z.T @ (g * zv)) / bsz - (z_sq.T @ (g * vf)) / bsz + L2 * vf

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w_lin -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Build per-byte lookup tables
    d = X.shape[1]
    T_lin = np.zeros((d, 256), dtype=np.float32)
    T_lat = np.zeros((d, 256, K), dtype=np.float32)
    off = 0
    for j in range(d):
        dim = enc_dim[j]
        E = enc[j]  # (256, dim)
        T_lin[j] = E @ w_lin[off:off + dim]
        T_lat[j] = E @ V[off:off + dim, :]
        off += dim

    # Write weights
    magic = 0x464D3131  # 'FM11'
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array(w0, dtype=np.float32).tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += T_lat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 256 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *T_lin = p + 1;
    const float *T_lat = T_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *latent_sum = calloc(K, sizeof(float));
    float *latent_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = 0.0f;
        for (int f = 0; f < K; f++) { latent_sum[f] = 0.0f; latent_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            linear_sum += T_lin[(long)j * 256 + byte];
            const float *lat = T_lat + ((long)j * 256 + byte) * K;
            for (int f = 0; f < K; f++) {
                float val = lat[f];
                latent_sum[f] += val;
                latent_sq_sum[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += latent_sum[f] * latent_sum[f] - latent_sq_sum[f];
        }
        interaction *= 0.5f;

        float score = w0 + linear_sum + interaction;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(latent_sum);
    free(latent_sq_sum);
    return 0;
}
```