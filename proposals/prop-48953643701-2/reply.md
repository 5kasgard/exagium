```hypothesis
Family: label-fm (second-order Factorization Machine with k=4 latent factors).
Why: Adult has 14 mixed ordinal/categorical features; FM captures pairwise interactions with O(d*k) parameters (d=14*256, k=4 → ~18k weights), far fewer than a full quadratic model. It is stronger than linear on tabular data with categorical features and much faster/cheaper than GBDT or MLP. Training uses Adam on logistic loss with fixed seed, deterministic, single-threaded.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ label-linear, the hypothesis is falsified.
```

```python
"""label-fm: Factorization Machine (2nd order) for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weights format (little-endian):
  magic=0x464D3231, d, k, C=2
  float32 bias
  float32 W[d][256]
  float32 V[d][256][k]
Inference: logit = bias + sum_j W[j][x_j] + 0.5*( (sum_j V[j][x_j])^2 - sum_j V[j][x_j]^2 ), then sigmoid, class 1 if p>0.5 else 0.
"""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 256, 600000, 100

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)

            # Forward
            # Linear part
            lin = bias + np.sum(W[np.arange(d), xb.T], axis=0)  # (b,)
            # FM part: sum_j V[j, x_j] -> (b, K)
            Vsum = np.sum(V[np.arange(d), xb.T], axis=0).T       # (b, K)
            Vsq  = np.sum(V[np.arange(d), xb.T]**2, axis=0).T    # (b, K)
            fm = 0.5 * np.sum(Vsum**2 - Vsq, axis=1)             # (b,)
            logit = lin + fm
            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)                   # (b,)

            # Gradients
            g_bias = np.mean(grad)
            # Linear weights: for each feature j, value v, accumulate grad where xb[:,j]==v
            gW = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gW[j], vals, grad)
            gW /= BATCH
            gW += L2 * W

            # V gradients: for each feature j, value v, and factor f
            # d/dV_{j,v,f} = grad * (Vsum_f - V_{j,v,f})
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                for f in range(K):
                    # Vsum_f per example
                    vsum_f = Vsum[:, f]          # (b,)
                    # V_{j,vals,f} per example
                    v_j = V[j, vals, f]          # (b,)
                    g = grad * (vsum_f - v_j)    # (b,)
                    np.add.at(gV[j, :, f], vals, g)
            gV /= BATCH
            gV += L2 * V

            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)

            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            W -= LR * (mW / (1 - beta1**t)) / (np.sqrt(vW / (1 - beta2**t)) + eps)

            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            V -= LR * (mV / (1 - beta1**t)) / (np.sqrt(vV / (1 - beta2**t)) + eps)

    # Write weights
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class (0 or 1).
 * Weights format: magic=0x464D3231, d, k, C; float32 bias, W[d][256], V[d][256][k].
 * C must be 2. k is small (e.g., 4). Deterministic, no allocations per record.
 */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || K > 16 || d <= 0 || d > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float Vsum[16];  // K <= 16
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = bias;
        for (int f = 0; f < K; f++) Vsum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Wj = W + (size_t)j * 256;
            const float *Vj = V + ((size_t)j * 256 + v) * K;
            lin += Wj[v];
            for (int f = 0; f < K; f++) Vsum[f] += Vj[f];
        }

        float fm = 0.0f;
        for (int f = 0; f < K; f++) {
            float v = Vsum[f];
            // subtract sum of squares for this feature across examples? No, we need per-example sum of squares.
            // But we can't easily get sum of squares without another loop. However, note:
            // FM formula: 0.5 * [ (sum_i V_i)^2 - sum_i V_i^2 ]
            // We have sum_i V_i in Vsum[f]. We need sum_i V_i^2.
            // We can compute it in the same loop above.
        }
        // Recompute with sum of squares
        // Actually, let's restructure: compute both in one pass.
        // We'll do it in the loop above. Let's rewrite the loop.

        // We'll restart the loop for clarity (cost is tiny).
        lin = bias;
        for (int f = 0; f < K; f++) Vsum[f] = 0.0f;
        float Vsq[16] = {0};
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Wj = W + (size_t)j * 256;
            const float *Vj = V + ((size_t)j * 256 + v) * K;
            lin += Wj[v];
            for (int f = 0; f < K; f++) {
                float vf = Vj[f];
                Vsum[f] += vf;
                Vsq[f]  += vf * vf;
            }
        }
        fm = 0.0f;
        for (int f = 0; f < K; f++) {
            float v = Vsum[f];
            fm += v * v - Vsq[f];
        }
        fm *= 0.5f;
        float logit = lin + fm;
        float prob = 1.0f / (1.0f + expf(-logit));
        best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```