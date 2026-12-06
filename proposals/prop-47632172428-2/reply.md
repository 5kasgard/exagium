```hypothesis
Propose label-fm: a second-order Factorization Machine with low-rank embeddings (k=8). 
Adult has strong pairwise interactions (e.g., education × occupation) that linear models miss; FM captures them with O(d·k) parameters. 
Training uses Adam on binary cross-entropy, deterministic, single-threaded. 
Inference computes the FM score in O(d·k) time, similar to label-linear cost. 
If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Model: y = b + Σ w_i[x_i] + 0.5 * ( (Σ v_i[x_i])^2 - Σ (v_i[x_i])^2 )
Exported as: magic 0x464D3231, d, k, C; float32 bias, W[d][256], V[d][256][k] (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-5, 64, 600000, 100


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
    assert C == 2

    rng = np.random.default_rng(SEED)
    # Parameters: bias, W[d,256], V[d,256,k]
    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = xb.shape[0]

            # Forward
            linear = bias + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            sumV = np.sum(V[np.arange(d), xb.T], axis=0)            # (B, k)
            sumV2 = np.sum(V[np.arange(d), xb.T] ** 2, axis=0)      # (B, k)
            fm = 0.5 * np.sum(sumV ** 2 - sumV2, axis=1)            # (B,)
            logits = linear + fm                                     # (B,)

            # Sigmoid + BCE gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)   # (B,)

            # Gradients
            g_bias = np.mean(grad)
            # W gradient: for each feature j, value v, add grad[b] to W[j,v]
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad)
            gW /= B
            gW += L2 * W

            # V gradient: for each feature j, value v, add grad[b] * (sumV[b] - V[j,v]) to V[j,v]
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                # sumV[b] - V[j, vals[b]]
                diff = sumV - V[j, vals]          # (B, k)
                # outer product of grad and diff per sample, then accumulate over batch
                # We can do: for each sample b, gV[j, vals[b]] += grad[b] * diff[b]
                for b in range(B):
                    gV[j, vals[b]] += grad[b] * diff[b]
            gV /= B
            gV += L2 * V

            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV

            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            W -= LR * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)
            V -= LR * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

    # Write weights
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D3231, int32 d, k, C; float32 bias; float32 W[d][256]; float32 V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;                     // bias
    const float *W = p; p += (long)d * 256; // W[d][256]
    const float *V = p;                    // V[d][256][k]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = (float *)malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float linear = bias;
        for (int j = 0; j < k; j++) sumV[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * k;
            for (int j2 = 0; j2 < k; j2++) sumV[j2] += Vjv[j2];
        }

        float fm = 0.0f;
        for (int j = 0; j < k; j++) fm += sumV[j] * sumV[j];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vjv = V + ((long)j * 256 + v) * k;
            for (int j2 = 0; j2 < k; j2++) fm -= Vjv[j2] * Vjv[j2];
        }
        fm *= 0.5f;

        float score = linear + fm;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sumV);
    return 0;
}
```