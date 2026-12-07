```hypothesis
Factorization machines model pairwise feature interactions via low-rank latent vectors, crucial for Adult where combinations like education×occupation are predictive. With rank k=8, adds only ~2k params/feature over linear, keeping inference ~O(d·k·C) ≈ 200 FLOPs/item. If dev accuracy ≤ 0.8524 (linear) or Ir/item > 2000 (mlp16), the approach fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via rank-k factors.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card types: ordinal z-scored (1 dim), categorical one-hot over training values.
Exports: magic 0x464D3130, d, k, C; float32 T_lin[d][256][C], T_lat[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_LAT, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 128, 600000, 100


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

    # Build per-column encoders: list of (256, dim_j) matrices
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256, 1)
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))

    # Total expanded dimension
    D = sum(dims)

    # Parameters: linear weights (D, C), latent factors (D, k), bias (C)
    scale_lin = math.sqrt(6.0 / D)
    scale_lat = math.sqrt(6.0 / D)
    W_lin = (rng.uniform(-1, 1, (D, C)) * scale_lin).astype(np.float32)
    W_lat = (rng.uniform(-1, 1, (D, K)) * scale_lat).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W_lin, W_lat, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute expanded design matrix Z (n, D)
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)  # (n, D)
    n = Z.shape[0]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]  # (b, D), (b,)

            # Forward: logits = z @ W_lin + 0.5 * sum_f [(z @ W_lat[:,f])^2 - z^2 @ W_lat[:,f]^2] + bias
            lin = z @ W_lin  # (b, C)
            # Interaction term per class (same latent factors shared across classes for efficiency)
            # Compute for each latent dimension f: (sum_d z_d * v_df)^2 - sum_d z_d^2 * v_df^2
            zv = z @ W_lat  # (b, K)
            zv2 = (z * z) @ (W_lat * W_lat)  # (b, K)
            inter = 0.5 * np.sum(zv * zv - zv2, axis=1, keepdims=True)  # (b, 1)
            logits = lin + inter + bias  # broadcast inter to (b, C)

            g = softmax_grad(logits, yy)  # (b, C)

            # Gradients
            grad_lin = z.T @ g + L2 * W_lin  # (D, C)
            # grad_lat: d/dV_f [0.5 * ( (z v_f)^2 - z^2 v_f^2 )] summed over batch and classes
            # g summed over classes: (b,) -> each sample contributes same to all latent dims
            g_sum = g.sum(axis=1, keepdims=True)  # (b, 1)
            # For each latent dim f: grad_v_f = z^T (g_sum * zv_f) - (z^2)^T (g_sum * v_f)
            # zv_f is (b,), v_f is (D,)
            grad_lat = z.T @ (g_sum * zv) - (z * z).T @ (g_sum * W_lat) + L2_LAT * W_lat  # (D, K)
            grad_bias = g.sum(axis=0)  # (C,)

            grads = [grad_lin, grad_lat, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export as per-byte lookup tables: T_lin[d][256][C], T_lat[d][256][K]
    T_lin_list, T_lat_list = [], []
    off = 0
    for j, E in enumerate(enc):
        d_j = dims[j]
        T_lin_list.append((E @ W_lin[off:off + d_j]).astype(np.float32))  # (256, C)
        T_lat_list.append((E @ W_lat[off:off + d_j]).astype(np.float32))  # (256, K)
        off += d_j

    T_lin_arr = np.stack(T_lin_list)  # (d, 256, C)
    T_lat_arr = np.stack(T_lat_list)  # (d, 256, K)

    magic = 0x464D3130  # 'FM10'
    d = X.shape[1]
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin_arr.astype("<f4").tobytes()
    out += T_lat_arr.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_lat = T_lin + (long)d * 256 * C;
    const float *bias = T_lat + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *zv = malloc(sizeof(float) * K);
    float *zv2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < K; f++) { zv[f] = 0.0f; zv2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            const float *lat_row = T_lat + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) scores[c] += lin_row[c];
            for (int f = 0; f < K; f++) {
                float w = lat_row[f];
                zv[f] += w;
                zv2[f] += w * w;
            }
        }

        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (zv[f] * zv[f] - zv2[f]);
            for (int c = 0; c < C; c++) scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```