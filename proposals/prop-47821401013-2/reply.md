```hypothesis
Factorization Machine (FM) with shared latent factors for pairwise feature interactions.
Adult income depends on feature crosses (education×occupation, age×hours, marital×relationship) which linear models miss.
FM captures 2nd-order interactions in O(d·k) time (k=8 latent dim) adding ~1k ops/item vs linear's ~200.
If dev accuracy ≤ 0.8524 or latency > 2× linear, the interaction benefit doesn't justify the cost.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via low-rank factors.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card: ordinal z-scored→255 bins, categorical→category index (255=unseen).
Exported as per-byte lookup tables: magic 0x464D5F31, d, k, C; float32 T_lin[d][256][C], V[d][256][k], bias[C]."""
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build per-feature encodings (same as label-linear)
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

    # FM parameters: linear weights per class, shared latent factors, bias
    # T_lin: [d, 256, C], V: [d, 256, K], bias: [C]
    T_lin = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [T_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: scores = bias + linear + interaction
            linear = np.zeros((bsz, C), np.float32)
            sum_f = np.zeros((bsz, K), np.float32)
            sum_f_sq = np.zeros((bsz, K), np.float32)

            for j in range(d):
                v = xb[:, j]
                linear += T_lin[j, v]
                Vf = V[j, v]                 # [bsz, K]
                sum_f += Vf
                sum_f_sq += Vf * Vf

            interaction = 0.5 * np.sum(sum_f * sum_f - sum_f_sq, axis=1, keepdims=True)  # [bsz, 1]
            scores = bias + linear
            scores[:, 1] += interaction.ravel()   # add interaction to class 1 only (asymmetric FM)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)   # [bsz, C]

            # Gradients
            grad_T_lin = np.zeros_like(T_lin)
            grad_V = np.zeros_like(V)
            grad_bias = grad_scores.sum(axis=0)

            for j in range(d):
                v = xb[:, j]
                # Linear gradient
                np.add.at(grad_T_lin[j], v, grad_scores)
                # Factor gradient: dL/dV = (sum_f - Vf) * grad_interaction
                # grad_interaction = grad_scores[:, 1] (since only class 1 gets interaction)
                g_int = grad_scores[:, 1:2] * (sum_f - V[j, v])   # [bsz, K]
                np.add.at(grad_V[j], v, g_int)

            # L2 regularization
            grad_T_lin += L2 * T_lin
            grad_V += L2 * V
            grad_bias += L2 * bias

            grads = [grad_T_lin, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, k, C; T_lin, V, bias
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1).
 * Weights: magic 0x464D5F31, int32 d, k, C; float32 T_lin[d][256][C], V[d][256][k], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *V = T_lin + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_f_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score0 = bias[0], score1 = bias[1];
        for (int u = 0; u < K; u++) { sum_f[u] = 0.0f; sum_f_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tlin = T_lin + ((long)j * 256 + v) * C;
            score0 += tlin[0];
            score1 += tlin[1];
            const float *vf = V + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = vf[u];
                sum_f[u] += val;
                sum_f_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_f[u] * sum_f[u] - sum_f_sq[u];
        score1 += 0.5f * inter;

        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```