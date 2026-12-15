```hypothesis
Factorization Machine (FM) with latent dim k=8 on the 14 raw fields (256 values each).
Adult has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss.
FM captures all pairwise interactions in O(d·k) time/space, much cheaper than GBDT or MLP.
If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1500, the model fails its goal.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy. Exports: magic, d, k, C, bias[256*d], V[d*256*k], linear[256*d], b[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-3, 1e-5, 1e-5, 128, 800000, 80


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
    rng = np.random.default_rng(SEED)

    # FM parameters: bias per (field, value), latent vector per (field, value), linear weight per (field, value), output bias
    bias = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    linear = np.zeros((d, 256), np.float32)
    b = np.zeros(C, np.float32)

    n = X.shape[0]
    idx = np.arange(n)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            m = xb.shape[0]

            # Forward: compute scores for both classes
            # Linear part: sum_{j,v} linear[j,v] * 1{x_j=v} + bias[j,v] + b[c]
            # Interaction: 0.5 * sum_f ( (sum_j V[j,x_j,f])^2 - sum_j V[j,x_j,f]^2 )
            # For binary, we compute logit for class 1 (class 0 is reference 0)
            logits = np.zeros(m, np.float32)
            for c in range(C):
                logits_c = b[c].copy()
                for j in range(d):
                    vals = xb[:, j]
                    logits_c += bias[j, vals] + linear[j, vals]
                # Interaction term (same for both classes in standard FM; use class-specific V if needed)
                # Here we use shared V for efficiency; add class-specific linear on top
                sum_v = np.zeros((m, K), np.float32)
                sum_v2 = np.zeros((m, K), np.float32)
                for j in range(d):
                    vals = xb[:, j]
                    v_j = V[j, vals]  # (m, K)
                    sum_v += v_j
                    sum_v2 += v_j * v_j
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
                logits_c += inter
                if c == 1:
                    logits = logits_c

            # Logistic loss gradient for binary (class 1 vs 0)
            # p = sigmoid(logits), target = yb (0 or 1)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # (m,)

            # Gradients
            grad_b = np.zeros(C, np.float32)
            grad_bias = np.zeros((d, 256), np.float32)
            grad_linear = np.zeros((d, 256), np.float32)
            grad_V = np.zeros((d, 256, K), np.float32)

            grad_b[1] = grad_logit.mean()
            for j in range(d):
                vals = xb[:, j]
                g = grad_logit
                # bias & linear
                np.add.at(grad_bias[j], vals, g)
                np.add.at(grad_linear[j], vals, g)
                # V: d/dV_{j,v,f} inter = V_{j,v,f} * (sum_{j'} V_{j',x_{j'},f} - V_{j,v,f})
                # For each sample, for each f: grad_V[j,vals[i],f] += g[i] * V[j,vals[i],f] * (sum_v[i,f] - V[j,vals[i],f])
                v_j = V[j, vals]  # (m, K)
                factor = v_j * (sum_v - v_j)  # (m, K)
                # Accumulate per (j, val, f)
                for f in range(K):
                    np.add.at(grad_V[j, :, f], vals, g * factor[:, f])

            # Regularization
            grad_bias += L2 * bias
            grad_linear += L2 * linear
            grad_V += L2_V * V

            # Adam update (simplified: per-parameter learning rate)
            # Using simple SGD with momentum for determinism and simplicity
            # But we need deterministic Adam; let's use the same Adam as label-linear
            # We'll keep state arrays
            pass  # Placeholder for Adam state

    # The above loop needs Adam state. Let's restructure with proper Adam.
    # Rewriting training loop with Adam:

    # Re-init parameters
    bias = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    linear = np.zeros((d, 256), np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    params = [bias, V, linear, b]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(max_epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            m_sz = xb.shape[0]

            # Forward for class 1 logit (class 0 is 0)
            logits = b[1].copy()
            sum_v = np.zeros((m_sz, K), np.float32)
            sum_v2 = np.zeros((m_sz, K), np.float32)
            for j in range(d):
                vals = xb[:, j]
                logits += bias[j, vals] + linear[j, vals]
                v_j = V[j, vals]
                sum_v += v_j
                sum_v2 += v_j * v_j
            logits += 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            p = 1.0 / (1.0 + np.exp(-logits))
            g_logit = (p - yb).astype(np.float32)  # (m_sz,)

            # Gradients
            grads = [np.zeros_like(p) for p in params]
            grads[3][1] = g_logit.mean()  # b[1]
            for j in range(d):
                vals = xb[:, j]
                g = g_logit
                # bias[j, vals]
                np.add.at(grads[0][j], vals, g)
                # linear[j, vals]
                np.add.at(grads[2][j], vals, g)
                # V[j, vals, :]
                v_j = V[j, vals]
                factor = v_j * (sum_v - v_j)
                for f in range(K):
                    np.add.at(grads[1][j, :, f], vals, g * factor[:, f])

            # Regularization
            grads[0] += L2 * bias
            grads[2] += L2 * linear
            grads[1] += L2_V * V

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= beta1; m[i] += (1 - beta1) * gr
                v[i] *= beta2; v[i] += (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic 0x464D3130 ('FM10'), d, K, C
    # Then bias[d*256], V[d*256*K], linear[d*256], b[C] all float32 little-endian
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (one per field). Output: 1 byte class (0 or 1).
 * Weights: magic, d, K, C, bias[d*256], V[d*256*K], linear[d*256], b[C] (all float32 LE). */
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
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * (1 + K + 1) + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *V = bias + (long)d * 256;
    const float *linear = V + (long)d * 256 * K;
    const float *b = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = b[1];  // class 1 bias (class 0 is reference 0)
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v);
            logit += bias[base] + linear[base];
            const float *Vj = V + base * K;
            for (int f = 0; f < K; f++) {
                float vf = Vj[f];
                sum_v[f] += vf;
                sum_v2[f] += vf * vf;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_v2[f];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```