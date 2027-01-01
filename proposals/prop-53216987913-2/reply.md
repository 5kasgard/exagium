```hypothesis
Factorization Machine (FM) with precomputed per-feature-value lookup tables. Captures all pairwise feature interactions via low-rank factors (rank=8), which are critical for tabular data like Adult (e.g., education×occupation, marital-status×sex). Inference is O(d·f) = 14×8 multiply-adds, far cheaper than GBDT. Trained with Adam on logistic loss, same preprocessing as label-linear. Fails if dev accuracy ≤ 0.8664 (GBDT) or instructions/item > 2000 (slower than MLP16).
```
```python
"""Factorization Machine for tabular label tasks: pairwise interactions via rank-f factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports per-byte lookup tables for O(d·f) inference."""
import json, math, struct, sys

import numpy as np

F = 8                 # factor rank
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Build encodings exactly like label-linear
    enc = []
    offs = [0]
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        offs.append(offs[-1] + E.shape[1])
    k = offs[-1]  # total expanded dimension

    # FM parameters: bias, linear weights (k), factor matrix (k x F)
    bias = np.float32(0.0)
    w = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, F)) * math.sqrt(6.0 / (k + F))).astype(np.float32)
    params = [bias, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Expanded design matrix Z (n x k) - sparse for categorical, dense for ordinal
    # We'll compute minibatch forward/backward on the fly using enc to avoid materializing Z
    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = len(yb)

            # Forward: compute logit = bias + sum_j linear_j + 0.5*(sum_f (sum_j V_jf)^2 - sum_j sum_f V_jf^2)
            # For each sample, accumulate linear_sum and fac_sum[F]
            linear_sum = np.full(b, bias, np.float32)
            fac_sum = np.zeros((b, F), np.float32)
            fac_sq_sum = np.zeros((b, F), np.float32)  # sum_j V_jf^2

            for j in range(xb.shape[1]):
                v = xb[:, j]  # (b,)
                E = enc[j]
                off = offs[j]
                nvals = E.shape[1]
                if nvals == 1:
                    # ordinal: E[v, 0] is scalar
                    ev = E[v, 0]  # (b,)
                    linear_sum += ev * w[off]
                    for f in range(F):
                        vf = V[off, f] * ev
                        fac_sum[:, f] += vf
                        fac_sq_sum[:, f] += vf * vf
                else:
                    # categorical: one-hot
                    for val in range(nvals):
                        mask = (v == val)
                        if not mask.any():
                            continue
                        linear_sum[mask] += w[off + val]
                        for f in range(F):
                            vf = V[off + val, f]
                            fac_sum[mask, f] += vf
                            fac_sq_sum[mask, f] += vf * vf

            interaction = 0.5 * np.sum(fac_sum * fac_sum - fac_sq_sum, axis=1)
            logit = linear_sum + interaction  # (b,)

            # Logistic loss gradient: dL/dlogit = sigmoid(logit) - y
            # y in {0,1}, so p = sigmoid(logit), grad = p - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)  # (b,)

            # Backward: accumulate gradients for bias, w, V
            g_bias = grad_logit.sum()
            g_w = np.zeros(k, np.float32)
            g_V = np.zeros((k, F), np.float32)

            for j in range(xb.shape[1]):
                v = xb[:, j]
                E = enc[j]
                off = offs[j]
                nvals = E.shape[1]
                if nvals == 1:
                    ev = E[v, 0]  # (b,)
                    g_w[off] += np.dot(grad_logit, ev)
                    for f in range(F):
                        vf = V[off, f] * ev
                        # d(interaction)/dV_jf = grad_logit * (fac_sum_f - vf)
                        g_V[off, f] += np.dot(grad_logit, fac_sum[:, f] - vf)
                else:
                    for val in range(nvals):
                        mask = (v == val)
                        if not mask.any():
                            continue
                        g_w[off + val] += grad_logit[mask].sum()
                        for f in range(F):
                            vf = V[off + val, f]
                            g_V[off + val, f] += np.dot(grad_logit[mask], fac_sum[mask, f] - vf)

            # Add L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            grads = [g_bias, g_w, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute lookup tables for inference: T_lin[d, 256], T_fac[d, 256, F]
    d = X.shape[1]
    T_lin = np.zeros((d, 256), np.float32)
    T_fac = np.zeros((d, 256, F), np.float32)
    for j in range(d):
        E = enc[j]
        off = offs[j]
        nvals = E.shape[1]
        if nvals == 1:
            # ordinal
            for v in range(256):
                ev = E[v, 0]
                T_lin[j, v] = ev * w[off]
                for f in range(F):
                    T_fac[j, v, f] = ev * V[off, f]
        else:
            # categorical
            for val in range(nvals):
                T_lin[j, val] = w[off + val]
                for f in range(F):
                    T_fac[j, val, f] = V[off + val, f]
            # unseen (255) stays zero

    # Export: magic, d, F, C(=2), bias, T_lin, T_fac
    # Magic: 0x464D3130 = "FM10"
    out = struct.pack("<4i", 0x464D3130, d, F, 2)
    out += struct.pack("<f", bias)
    out += T_lin.astype("<f4").tobytes()
    out += T_fac.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic(4), d, F, C, bias, T_lin[d][256], T_fac[d][256][F] (all float32 LE). */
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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || F < 1 || F > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20 + 4L * d * 256 + 4L * d * 256 * F;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float bias = *p++; p++;
    const float *T_lin = p; p += (long)d * 256;
    const float *T_fac = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fac_sum = malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int f = 0; f < F; f++) fac_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_sum += T_lin[(long)j * 256 + v];
            const float *tf = T_fac + ((long)j * 256 + v) * F;
            for (int f = 0; f < F; f++) fac_sum[f] += tf[f];
        }

        float inter = 0.0f;
        for (int f = 0; f < F; f++) {
            float s = fac_sum[f];
            inter += s * s;
        }
        // subtract sum of squares of per-feature contributions
        float sq_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tf = T_fac + ((long)j * 256 + v) * F;
            for (int f = 0; f < F; f++) {
                float val = tf[f];
                sq_sum += val * val;
            }
        }
        inter = 0.5f * (inter - sq_sum);
        float logit = lin_sum + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```