```hypothesis
Family: moelr (Mixture of Experts Logistic Regression). Trains K=4 linear experts with a linear gating network via joint gradient descent on mixture NLL. Captures piecewise-linear decision boundaries at ~3x linear cost (est. 2150 Ir/item) by sharing feature encoding. Beats GBDT (0.8664) if local linear regions suffice; fails if highly non-linear interactions need tree depth >1.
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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    enc = []
    dims = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))

    d_prime = sum(dims)
    n = X.shape[0]
    offsets = np.cumsum([0] + dims[:-1])

    W_g = (rng.uniform(-1, 1, (d_prime, K)) * math.sqrt(6.0 / d_prime)).astype(np.float32)
    b_g = np.zeros(K, np.float32)
    W_e = (rng.uniform(-1, 1, (K, d_prime, C)) * math.sqrt(6.0 / d_prime)).astype(np.float32)
    b_e = np.zeros((K, C), np.float32)

    params = [W_g, b_g, W_e, b_e]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yy = y[idx]
            B = len(idx)

            gating_logits = np.zeros((B, K), np.float32)
            expert_logits = np.zeros((B, K, C), np.float32)

            for j in range(d):
                off = offsets[j]
                dim_j = dims[j]
                vals = xb[:, j]
                E = enc[j]
                W_g_j = W_g[off:off + dim_j]
                gating_logits += E[vals] @ W_g_j
                for k in range(K):
                    W_e_j = W_e[k, off:off + dim_j]
                    expert_logits[:, k] += E[vals] @ W_e_j

            gating_logits += b_g
            expert_logits += b_e[None, :, :]

            gating_logits -= gating_logits.max(axis=1, keepdims=True)
            gate = np.exp(gating_logits)
            gate /= gate.sum(axis=1, keepdims=True)

            expert_logits -= expert_logits.max(axis=2, keepdims=True)
            expert_probs = np.exp(expert_logits)
            expert_probs /= expert_probs.sum(axis=2, keepdims=True)

            combined = (gate[:, :, None] * expert_probs).sum(axis=1)

            grad_combined = np.zeros_like(combined)
            grad_combined[np.arange(B), yy] = -1.0 / (combined[np.arange(B), yy] + 1e-12)

            grad_gate = (grad_combined[:, None, :] * expert_probs).sum(axis=2)
            grad_expert_probs = gate[:, :, None] * grad_combined[:, None, :]

            sum_grad_expert = (grad_expert_probs * expert_probs).sum(axis=2, keepdims=True)
            grad_expert_logits = expert_probs * (grad_expert_probs - sum_grad_expert)

            sum_grad_gate = (grad_gate * gate).sum(axis=1, keepdims=True)
            grad_gating_logits = gate * (grad_gate - sum_grad_gate)

            grad_W_g = np.zeros_like(W_g)
            grad_b_g = grad_gating_logits.sum(axis=0)
            grad_W_e = np.zeros_like(W_e)
            grad_b_e = grad_expert_logits.sum(axis=0)

            for j in range(d):
                off = offsets[j]
                dim_j = dims[j]
                vals = xb[:, j]
                E = enc[j]
                E_vals = E[vals]
                grad_W_g[off:off + dim_j] += E_vals.T @ grad_gating_logits
                for k in range(K):
                    grad_W_e[k, off:off + dim_j] += E_vals.T @ grad_expert_logits[:, k]

            grad_W_g += L2 * W_g
            grad_W_e += L2 * W_e

            grads = [grad_W_g, grad_b_g, grad_W_e, grad_b_e]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    W = K + K * C
    T = np.zeros((d, 256, W), np.float32)
    for j in range(d):
        off = offsets[j]
        dim_j = dims[j]
        E = enc[j]
        W_g_j = W_g[off:off + dim_j]
        W_e_j = W_e[:, off:off + dim_j, :]
        T[j, :, :K] = E @ W_g_j
        for k in range(K):
            T[j, :, K + k * C:K + (k + 1) * C] = E @ W_e_j[k]

    magic = 0x4D4F4531
    header = struct.pack("<5i", magic, d, K, C, W)
    out = header + T.astype("<f4").tobytes() + b_g.astype("<f4").tobytes() + b_e.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x4D4F4531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], W = hd[4];
    if (C != 2 || K < 1 || C < 1 || W != K + K * C) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * W + K + K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b_g = T + (long)d * 256 * W;
    const float *b_e = b_g + K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *gating_logits = malloc(sizeof(float) * K);
    float *expert_logits = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < K; u++) gating_logits[u] = b_g[u];
        for (int u = 0; u < K; u++)
            for (int c = 0; c < C; c++)
                expert_logits[u * C + c] = b_e[u * C + c];

        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int u = 0; u < K; u++) gating_logits[u] += t[u];
            for (int u = 0; u < K; u++)
                for (int c = 0; c < C; c++)
                    expert_logits[u * C + c] += t[K + u * C + c];
        }

        float max_g = gating_logits[0];
        for (int u = 1; u < K; u++) if (gating_logits[u] > max_g) max_g = gating_logits[u];
        float sum_g = 0.0f;
        for (int u = 0; u < K; u++) {
            gating_logits[u] = expf(gating_logits[u] - max_g);
            sum_g += gating_logits[u];
        }
        for (int u = 0; u < K; u++) gating_logits[u] /= sum_g;

        float combined[2] = {0.0f, 0.0f};
        for (int u = 0; u < K; u++) {
            float max_e = expert_logits[u * C];
            for (int c = 1; c < C; c++) if (expert_logits[u * C + c] > max_e) max_e = expert_logits[u * C + c];
            float sum_e = 0.0f;
            float probs[2];
            for (int c = 0; c < C; c++) {
                probs[c] = expf(expert_logits[u * C + c] - max_e);
                sum_e += probs[c];
            }
            for (int c = 0; c < C; c++) {
                probs[c] /= sum_e;
                combined[c] += gating_logits[u] * probs[c];
            }
        }

        unsigned char best = (combined[1] > combined[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```