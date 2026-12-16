```hypothesis
Family: label-fm (Factorization Machine for tabular label tasks).
Why: Adult has known feature interactions (e.g., education × occupation, capital-gain × hours-per-week). A rank-8 FM adds only ~32K params (14 features × 256 values × 8) to the linear model, capturing all pairwise interactions in O(d·k) time. It should exceed label-linear's 0.8524 accuracy while staying well under label-gbdt's 7570 Ir/item.
Fail signal: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
"""Factorization Machine for tabular label tasks with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D3131, d, k, C; float32 T[d][256][C] (linear), b1[C], V[d][256][k] (FM vectors)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100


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

    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k_lin = Z.shape

    # Linear weights
    W_lin = np.zeros((k_lin, C), np.float32)
    b_lin = np.zeros(C, np.float32)

    # FM vectors: one k-dim vector per (feature, value)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    params = [W_lin, b_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]; yy = y[idx]

            # Linear part
            z = Z[idx]
            lin = z @ W_lin + b_lin

            # FM part: 0.5 * [(sum v)^2 - sum(v^2)] per class
            # V_x: (batch, K) = sum over features of V[feat, value]
            V_x = np.zeros((len(idx), K), np.float32)
            V_x_sq = np.zeros((len(idx), K), np.float32)
            for j in range(d):
                v = V[j, xb[:, j]]  # (batch, K)
                V_x += v
                V_x_sq += v * v
            fm = 0.5 * (V_x * V_x - V_x_sq) @ np.ones((K, C), np.float32)  # broadcast to C classes

            logits = lin + fm
            g = softmax_grad(logits, yy)

            # Gradients
            g_lin_W = z.T @ g + L2 * W_lin
            g_lin_b = g.sum(0)

            # FM gradients: d/dV = (sum_v - v) * g  (for each class, but we sum over classes since g is per-class)
            # g is (batch, C), we need per-class FM vectors? No, FM vectors are shared across classes in standard FM.
            # But our FM term is shared across classes (same interaction for all classes). Let's make it per-class for more capacity.
            # Actually, standard FM for multi-class: V is (features, values, K, C). That's too big.
            # Simpler: FM is shared, gradient w.r.t V is sum_c g_c * (V_x - v) = (V_x - v) * sum_c g_c
            g_sum = g.sum(axis=1, keepdims=True)  # (batch, 1)
            g_V = np.zeros_like(V)
            for j in range(d):
                v = V[j, xb[:, j]]  # (batch, K)
                # (V_x - v) * g_sum -> (batch, K)
                grad_v = (V_x - v) * g_sum
                np.add.at(g_V[j], xb[:, j], grad_v)
            g_V += L2_FM * V

            grads = [g_lin_W, g_lin_b, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export per-byte lookup tables for linear part (like label-linear)
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W_lin[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]

    out = struct.pack("<4i", 0x464D3131, d, K, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte (class index).
 * Weights: magic 0x464D3131, d, K, C; T[d][256][C] (linear), b1[C], V[d][256][K] (FM). */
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    const float *V = b1 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) lin[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin[c] += t[c];
        }

        // FM part: shared across classes
        memset(sum_v, 0, sizeof(float) * K);
        memset(sum_v_sq, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                sum_v[u] += val;
                sum_v_sq[u] += val * val;
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < K; u++) fm += 0.5f * (sum_v[u] * sum_v[u] - sum_v_sq[u]);

        // Add FM to all classes (shared interaction)
        for (int c = 0; c < C; c++) lin[c] += fm;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (lin[c] > lin[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```