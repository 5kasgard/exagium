```hypothesis
Factorization Machine (FM) captures pairwise feature interactions crucial for tabular data like Adult, where linear models miss interactions (e.g., education × occupation). FM adds only O(k·d) parameters (k=8 factors, d=14 features) and computes interactions in O(k·d) time. Expect >0.855 accuracy (beating label-linear's 0.8524) at ~1500 Ir/item (2× label-linear). Failure: accuracy ≤0.852 or Ir/item ≥2500.
```

```python
"""Factorization Machine for tabular label tasks: pairwise interactions via low-rank factors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy. Exports per-byte lookup tables.
Format: magic 0x464D31, d, k, C; float32 T_lin[d][256][C], T_fac[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize per-byte tables: T_lin[d, 256, C], T_fac[d, 256, K]
    T_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    T_fac = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_lin = np.zeros_like(T_lin); v_lin = np.zeros_like(T_lin)
    m_fac = np.zeros_like(T_fac); v_fac = np.zeros_like(T_fac)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    t = 0

    n = X_bytes.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_bytes[idx]
            yy = y[idx]
            bs = len(yy)

            # Forward: compute scores for both classes
            scores = np.zeros((bs, C), np.float32)
            scores += bias
            # Linear part
            for j in range(d):
                v = Xb[:, j]
                scores += T_lin[j, v]
            # Interaction part (shared)
            inter = np.zeros(bs, np.float32)
            for f in range(K):
                sum_vxf = np.zeros(bs, np.float32)
                sum_v2xf = np.zeros(bs, np.float32)
                for j in range(d):
                    v = Xb[:, j]
                    val = T_fac[j, v, f]
                    sum_vxf += val
                    sum_v2xf += val * val
                inter += 0.5 * (sum_vxf * sum_vxf - sum_v2xf)
            scores += inter[:, None]

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grads = probs / bs  # (bs, C)

            # Gradients for linear and bias
            g_lin = np.zeros_like(T_lin)
            g_bias = grads.sum(axis=0)
            for j in range(d):
                v = Xb[:, j]
                for c in range(C):
                    np.add.at(g_lin[j, :, c], v, grads[:, c])

            # Gradients for factors
            g_fac = np.zeros_like(T_fac)
            # dL/dinter = sum_c grads[:,c] (since inter added to both classes)
            dl_dinter = grads.sum(axis=1)  # (bs,)
            for f in range(K):
                sum_vxf = np.zeros(bs, np.float32)
                for j in range(d):
                    v = Xb[:, j]
                    sum_vxf += T_fac[j, v, f]
                for j in range(d):
                    v = Xb[:, j]
                    # dinter/dT_fac[j,v,f] = sum_vxf - T_fac[j,v,f]
                    deriv = (sum_vxf - T_fac[j, v, f]) * dl_dinter
                    np.add.at(g_fac[j, :, f], v, deriv)

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Linear
            m_lin = beta1 * m_lin + (1 - beta1) * (g_lin + L2 * T_lin)
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            T_lin -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Factors
            m_fac = beta1 * m_fac + (1 - beta1) * (g_fac + L2 * T_fac)
            v_fac = beta2 * v_fac + (1 - beta2) * (g_fac * g_fac)
            m_hat = m_fac / (1 - beta1 ** t)
            v_hat = v_fac / (1 - beta2 ** t)
            T_fac -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += T_fac.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax of 2).
 * Weights: magic(0x464D31), d, k, C; T_lin[d][256][C], T_fac[d][256][k], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_fac = T_lin + (long)d * 256 * C;
    const float *bias = T_fac + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2], sum_vxf[64], sum_v2xf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = bias[0]; scores[1] = bias[1];

        // Linear part
        for (int j = 0; j < d; j++) {
            const float *lin = T_lin + ((long)j * 256 + xi[j]) * C;
            scores[0] += lin[0];
            scores[1] += lin[1];
        }

        // Interaction part
        for (int f = 0; f < K; f++) {
            sum_vxf[f] = 0.0f;
            sum_v2xf[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *fac = T_fac + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = fac[f];
                sum_vxf[f] += v;
                sum_v2xf[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            inter += 0.5f * (sum_vxf[f] * sum_vxf[f] - sum_v2xf[f]);
        }
        scores[0] += inter;
        scores[1] += inter;

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```