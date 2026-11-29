```hypothesis
Family: label-fm (Factorization Machine with K=8 latent factors).  
Why: The Adult dataset has strong feature interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. FM captures pairwise interactions via low-rank factors, adding only ~130 KB to weights and ~2K FLOPs/item. It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower latency.  
Failure signal: If dev accuracy ≤ 0.853 or inference cost > 2× label-linear, the factor dimension or regularization needs tuning.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encoding: ordinal z-scored, categorical one-hot over training values.
Model: logit = bias + sum_f w_f x_f + 0.5 sum_k [(sum_f v_fk x_f)^2 - sum_f (v_fk x_f)^2]
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: int32 magic=0x464D31, d, K, C; float32 lin[d][256], fac[d][256][K], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x464D31  # "FM1"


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

    # Build per-column encodings E_j: 256 x k_j
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                               # 256 x num_cat

    # Full encoded matrix Z: n x k
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Parameters
    w = np.zeros(k, np.float32)
    V = (rng.uniform(-1, 1, (k, K)) * math.sqrt(6.0 / k)).astype(np.float32)
    bias = np.float32(0.0)
    params = [w, V, bias[None]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            lin = z @ w + bias
            sum_fac = z @ V                    # B x K
            sum_sq_fac = (z * z) @ (V * V)     # B x K
            inter = 0.5 * np.sum(sum_fac * sum_fac - sum_sq_fac, axis=1)
            logit = lin + inter
            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yy).astype(np.float32)          # B
            # Gradients
            gw = z.T @ grad_logit + L2 * w
            # dlogit/dV_fk = x_f * (sum_fac_k - V_fk * x_f)
            # For batch: V_grad = sum_b grad_b * (z_b[:, :, None] * (sum_fac_b[None, :] - V[None, :, :] * z_b[:, :, None]))
            # Vectorized:
            #   term = grad_logit[:, None] * (sum_fac - z @ V)  # B x K? Wait.
            # Better: use formula d inter / d V = z^T * (grad_logit[:,None] * sum_fac) - (z^2)^T * (grad_logit[:,None] * V)
            # Actually: inter = 0.5 sum_k ( (z v_k)^2 - z^2 v_k^2 )
            # d inter / d V_fk = v_fk (z_f^2) ??? Let's re-derive carefully.
            # sum_fac_k = sum_f z_f V_fk
            # sum_sq_fac_k = sum_f z_f^2 V_fk^2
            # inter = 0.5 sum_k (sum_fac_k^2 - sum_sq_fac_k)
            # d inter / d V_fk = 0.5 * (2 sum_fac_k * z_f - 2 z_f^2 V_fk) = z_f * (sum_fac_k - z_f V_fk)
            # So for batch: d inter / d V = z[:, :, None] * (sum_fac[:, None, :] - z[:, :, None] * V[None, :, :])  -> B x k x K
            # Then multiply by grad_logit[:, None, None] and sum over batch.
            # sum_fac shape B x K, z shape B x k, V shape k x K
            diff = sum_fac[:, None, :] - z[:, :, None] * V[None, :, :]   # B x k x K
            gV = np.sum(grad_logit[:, None, None] * z[:, :, None] * diff, axis=0) + L2 * V   # k x K
            gbias = np.sum(grad_logit) + L2 * bias
            grads = [gw, gV, np.array([gbias], np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables per original column
    d = X.shape[1]
    lin_tab = np.zeros((d, 256), np.float32)
    fac_tab = np.zeros((d, 256, K), np.float32)
    off = 0
    for j, E in enumerate(enc):
        kj = E.shape[1]
        lin_tab[j] = (E.astype(np.float32) @ w[off:off + kj]).astype(np.float32)
        fac_tab[j] = (E.astype(np.float32) @ V[off:off + kj]).astype(np.float32)
        off += kj

    # Write weights
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += lin_tab.astype("<f4").tobytes()
    out += fac_tab.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + K) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *fac = lin + (long)d * 256;
    const float *bias = fac + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_fac = calloc(K, sizeof(float));
    float *sum_sq_fac = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        memset(sum_fac, 0, K * sizeof(float));
        memset(sum_sq_fac, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += lin[(long)j * 256 + v];
            const float *fptr = fac + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float f = fptr[kk];
                sum_fac[kk] += f;
                sum_sq_fac[kk] += f * f;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_fac[kk];
            inter += 0.5f * (s * s - sum_sq_fac[kk]);
        }
        logit += inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_fac); free(sum_sq_fac);
    return 0;
}
```