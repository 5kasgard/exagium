```hypothesis
Factorization Machine (FM) for tabular byte features: each of 14 fields × 256 values gets a linear weight and k-dim embedding; pairwise dot products model feature interactions. Ideal for mixed ordinal/categorical Adult data—more expressive than linear, far cheaper than GBDT. Fails if dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 2325 (label-mlp16).
```
```python
"""Factorization Machine for tabular byte features (14 fields × 256 values).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy. Binary FM: logit = b + Σ w[f,v] + Σ_{f<g} ⟨v[f,v], v[g,u]⟩.
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(300000/n)), k=8.
Exports: magic 0x464D31, d, k, C=2; float32 bias[2], W[d,256], V[d,256,k] (class 1 only; class 0 is zero)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias (scalar for class 1), W[d,256], V[d,256,K]
    bias = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: compute logits for class 1
            logits = np.full(bsz, bias, dtype=np.float32)
            # Linear part
            for f in range(d):
                logits += W[f, xb[:, f]]
            # Pairwise interactions
            for f in range(d):
                vf = V[f, xb[:, f]]  # (bsz, K)
                for g in range(f + 1, d):
                    vg = V[g, xb[:, g]]
                    logits += np.sum(vf * vg, axis=1)

            # Logistic loss gradient
            # p = sigmoid(logits) for class 1; target yb (0 or 1)
            # dL/dlogit = p - y
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # (bsz,)

            # Gradients
            g_bias = grad_logit.mean()
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)

            for f in range(d):
                vals = xb[:, f]
                np.add.at(g_W[f], vals, grad_logit) / bsz
                # Interaction gradients: for each g>f, grad_V[f,val] += grad_logit * V[g, x_g]
                vf_grad = np.zeros((bsz, K), dtype=np.float32)
                for g in range(f + 1, d):
                    vg = V[g, xb[:, g]]
                    vf_grad += grad_logit[:, None] * vg
                np.add.at(g_V[f], vals, vf_grad) / bsz

                # Symmetric: for g<f, grad_V[f,val] += grad_logit * V[g, x_g]
                for g in range(f):
                    vg = V[g, xb[:, g]]
                    vf_grad = grad_logit[:, None] * vg
                    np.add.at(g_V[f], vals, vf_grad) / bsz

            # L2 regularization
            g_W += L2 * W
            g_V += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Export: magic, d, K, C; bias[2] (class0=0, class1=bias), W[d,256], V[d,256,K]
    magic = 0x464D31  # 'FM1'
    bias_arr = np.array([0.0, bias], dtype=np.float32)
    out = struct.pack("<4i", magic, d, K, C)
    out += bias_arr.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Binary FM: logit = b + Σ_f W[f,x_f] + Σ_{f<g} ⟨V[f,x_f], V[g,x_g]⟩.
 * Predict class 1 if logit > 0 else 0. Weights: magic, d, K, C=2; float32 bias[2], W[d,256], V[d,256,K]. */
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
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * (2L + (long)d * 256L + (long)d * 256L * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += 2;          // bias[0]=0, bias[1]=b
    const float *W = p; p += (long)d * 256; // W[d][256]
    const float *V = p;                     // V[d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vbuf = malloc(sizeof(float) * d * K); // accumulate V[f, x_f] for dot products

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Load embeddings for this record
        for (int f = 0; f < d; f++) {
            const float *vf = V + ((long)f * 256 + xi[f]) * K;
            memcpy(vbuf + (long)f * K, vf, sizeof(float) * K);
        }

        // Linear part + bias
        float logit = bias[1];
        for (int f = 0; f < d; f++) logit += W[f * 256 + xi[f]];

        // Pairwise dot products
        for (int f = 0; f < d; f++) {
            const float *vf = vbuf + (long)f * K;
            for (int g = f + 1; g < d; g++) {
                const float *vg = vbuf + (long)g * K;
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) sum += vf[kk] * vg[kk];
                logit += sum;
            }
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```