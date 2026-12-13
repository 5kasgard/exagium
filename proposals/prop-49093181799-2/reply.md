```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank latent vectors, which are known to be effective on tabular data like Adult where interactions (e.g., education×occupation) matter. This family adds a degree-2 FM head on top of the same per-column encodings used by label-linear, keeping inference fast (O(d·K) per item) and parameters small (~20K for K=4). If it fails to beat linear, it's because the linear model already captures most signal or rank K=4 is insufficient.
```
```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes columns as in label-linear: ordinal z-scored, categorical one-hot.
Learns per-column linear weights (C) and latent vectors (C*K) via Adam.
Exports per-byte lookup tables: magic 0x464D3231, d, K, C; float32 bias[C];
then for each column j, each value v: linear[C], latent[C*K]."""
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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices E_j [256, d_j] as in label-linear
    E_list = []
    d_list = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        E_list.append(E)
        d_list.append(E.shape[1])

    # Parameters: global_bias[C], W1_lin_j[d_j, C], W1_lat_j[d_j, C*K]
    params = []
    param_shapes = []
    # global bias
    params.append(np.zeros(C, np.float32))
    param_shapes.append(("bias", C))
    for j in range(d):
        dj = d_list[j]
        Wlin = (rng.uniform(-1, 1, (dj, C)) * math.sqrt(6.0 / dj)).astype(np.float32)
        params.append(Wlin)
        param_shapes.append(("lin", j, dj, C))
        Wlat = (rng.uniform(-1, 1, (dj, C * K)) * math.sqrt(6.0 / (dj * K))).astype(np.float32)
        params.append(Wlat)
        param_shapes.append(("lat", j, dj, C * K))

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            # Accumulators
            linear_sum = np.zeros((B, C), np.float32)
            latent_sum = np.zeros((B, C, K), np.float32)
            latent_sq_sum = np.zeros((B, C, K), np.float32)

            for j in range(d):
                # Get encoding for this column for the batch
                vals = Xb[:, j]
                Ej = E_list[vals]          # (B, dj)
                # Linear part
                Wlin = params[1 + 2*j]     # (dj, C)
                linear_sum += Ej @ Wlin
                # Latent part
                Wlat = params[2 + 2*j]     # (dj, C*K)
                latent = (Ej @ Wlat).reshape(B, C, K)   # (B, C, K)
                latent_sum += latent
                latent_sq_sum += latent * latent

            # Interaction
            interaction = 0.5 * np.sum(latent_sum * latent_sum - latent_sq_sum, axis=2)  # (B, C)
            scores = params[0] + linear_sum + interaction  # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Backward
            grads = [np.zeros_like(p) for p in params]
            # global bias
            grads[0] = grad_scores.sum(axis=0)

            # Per column
            for j in range(d):
                vals = Xb[:, j]
                Ej = E_list[vals]          # (B, dj)
                # Gradient wrt linear_sum
                grad_linear = grad_scores  # (B, C)
                grads[1 + 2*j] = Ej.T @ grad_linear

                # Gradient wrt interaction
                grad_inter = grad_scores   # (B, C)
                # d interaction / d latent_sum = latent_sum
                # d interaction / d latent_sq_sum = -0.5
                # So grad wrt latent = grad_inter * (latent_sum - 0.5 * 2 * latent) = grad_inter * (latent_sum - latent)
                # But careful: interaction_c = 0.5 * sum_f (sum_v[f]^2 - sum_v2[f])
                # d/d v_j[f] = sum_v[f] - v_j[f]
                Wlat = params[2 + 2*j]
                latent = (Ej @ Wlat).reshape(B, C, K)
                grad_latent = grad_inter[:, :, None] * (latent_sum - latent)  # (B, C, K)
                grad_latent_flat = grad_latent.reshape(B, C * K)
                grads[2 + 2*j] = Ej.T @ grad_latent_flat

            # L2 regularization on weights (not bias)
            for i, (p, shape) in enumerate(zip(params, param_shapes)):
                if shape[0] != "bias":
                    grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: compute per-byte lookup tables
    # Format: magic, d, K, C; bias[C]; then for each column j, each value v: linear[C], latent[C*K]
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += params[0].astype("<f4").tobytes()  # bias
    for j in range(d):
        Ej = E_list[j]  # (256, dj)
        Wlin = params[1 + 2*j]
        Wlat = params[2 + 2*j]
        Tlin = (Ej @ Wlin).astype("<f4")   # (256, C)
        Tlat = (Ej @ Wlat).astype("<f4")   # (256, C*K)
        # Interleave per value: linear then latent
        for v in range(256):
            out += Tlin[v].tobytes()
            out += Tlat[v].tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x464D3231, d, K, C; float32 bias[C];
 *   for each column j (0..d-1), each value v (0..255):
 *     float32 linear[C], latent[C*K]
 * Each input record is d bytes; output is one byte (class index). */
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
    uint8_t *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x464D3231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }

    float *bias = (float *)(hd + 4);
    size_t per_col = 256 * (C + C * K) * sizeof(float);
    size_t expected = 16 + C * sizeof(float) + d * per_col;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *latent_sum = malloc(C * K * sizeof(float));
    float *latent_sq_sum = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        memset(latent_sum, 0, C * K * sizeof(float));
        memset(latent_sq_sum, 0, C * K * sizeof(float));

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            // pointer to this column's table for value v
            float *col_base = (float *)(wbuf + 16 + C * sizeof(float) + j * per_col + v * (C + C * K) * sizeof(float));
            float *lin = col_base;
            float *lat = col_base + C;
            for (int c = 0; c < C; c++) {
                scores[c] += lin[c];
                for (int f = 0; f < K; f++) {
                    float l = lat[c * K + f];
                    latent_sum[c * K + f] += l;
                    latent_sq_sum[c * K + f] += l * l;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = latent_sum[c * K + f];
                inter += s * s - latent_sq_sum[c * K + f];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```