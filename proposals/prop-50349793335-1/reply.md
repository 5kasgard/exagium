```hypothesis
Factorization Machine (FM) with 8-dim embeddings directly on the 14 byte features. Adult has strong pairwise interactions (education×occupation, marital-status×relationship, etc.) which FMs capture efficiently with O(d·k) inference. Unlike GBDT, FMs are parameter-efficient and differentiable; unlike linear models, they model all 91 feature pairs. With k=8, ~30KB weights, ~1100 Ir/item. Expect 0.872+ dev accuracy (beating GBDT's 0.8664). If dev accuracy ≤0.865, the interaction rank is insufficient for this task.
```
```python
"""Factorization Machine for tabular label tasks: 2nd-order FM with k=8 embeddings per feature value.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy+stdlib only.
Exports: magic 0x464D3231, d, k, C, w0[f4], W[d][256][f4], V[d][256][k][f4]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 800000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: w0, W[d,256], V[d,256,K]
    w0 = np.array(0.0, dtype=np.float32)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            linear = w0 + np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # [B]
            # FM interaction: 0.5 * sum_f ( (sum_j V_jf)^2 - sum_j V_jf^2 )
            V_x = V[np.arange(d)[:, None], xb.T]  # [d, B, K]
            sum_V = V_x.sum(axis=0)               # [B, K]
            sum_V2 = (V_x * V_x).sum(axis=0)      # [B, K]
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))  # [B]
            logits = linear + inter
            probs = sigmoid(logits)

            # Gradients (binary cross-entropy)
            grad_logits = (probs - yb).astype(np.float32)  # [B]

            # w0 grad
            gw0 = grad_logits.mean()

            # W grad: [d, 256]
            gW = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gW[j], vals, grad_logits)
            gW /= bsz
            gW += L2 * W

            # V grad: [d, 256, K]
            gV = np.zeros_like(V)
            # For each factor f: d/dV_jvf = 0.5 * 2 * (sum_V_f - V_jvf) * grad = (sum_V_f - V_jvf) * grad
            # sum_V_f per sample: [B, K]
            for j in range(d):
                vals = xb[:, j]
                V_j = V_x[j]  # [B, K]
                # grad per sample per factor: (sum_V - V_j) * grad_logits[:,None]
                gV_j = (sum_V - V_j) * grad_logits[:, None]  # [B, K]
                np.add.at(gV[j], vals, gV_j)
            gV /= bsz
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += np.array(w0, dtype="<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (2nd order) inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3231, d, K, C, w0[f4], W[d][256][f4], V[d][256][K][f4] */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float (*W)[256] = (const float (*)[256])p; p += d * 256;
    const float (*V)[256][K] = (const float (*)[256][K])p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear += W[j][v];
            for (int f = 0; f < K; f++) {
                float vf = V[j][v][f];
                sum_V[f] += vf;
                sum_V2[f] += vf * vf;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_V[f];
            inter += 0.5f * (sv * sv - sum_V2[f]);
        }
        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```