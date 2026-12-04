```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank embeddings, improving on linear models for tabular data. Expected to beat label-linear on Adult due to known interactions (e.g., education-occupation). If it fails, it may be due to insufficient training data for interaction terms or optimization difficulties.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 15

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

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = xb.shape[0]

            # Forward
            linear = np.sum(w[np.arange(d), xb.T], axis=0)  # (b,)
            V_per = V[np.arange(d), xb.T]                   # (d, b, K)
            sum_v = np.sum(V_per, axis=0)                   # (b, K)
            sum_v_sq = np.sum(V_per**2, axis=0)             # (b, K)
            interaction = 0.5 * np.sum(sum_v**2 - sum_v_sq, axis=1)  # (b,)
            score = linear + interaction + bias

            # Loss gradient wrt score
            sigmoid = 1.0 / (1.0 + np.exp(-score))
            grad_score = (sigmoid - yb) / bsize  # (b,)

            # Gradient for linear weights
            grad_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(grad_w[j], xb[:, j], grad_score)
            grad_w += 2 * L2 * w

            # Gradient for V
            grad_V = np.zeros_like(V)
            for j in range(d):
                diff = sum_v - V_per[j]  # (b, K)
                g = grad_score[:, None] * diff  # (b, K)
                for k in range(K):
                    np.add.at(grad_V[j, :, k], xb[:, j], g[:, k])
            grad_V += 2 * L2 * V

            # Gradient for bias
            grad_b = np.sum(grad_score)

            # Adam update
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            m_w_hat = m_w / (1 - beta1**t)
            v_w_hat = v_w / (1 - beta2**t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1**t)
            v_V_hat = v_V / (1 - beta2**t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_b_hat = m_b / (1 - beta1**t)
            v_b_hat = v_b / (1 - beta2**t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

    # Write weights.bin
    header = struct.pack("<4i", 0x464D4C31, d, K, C)
    w_bytes = w.astype("<f4").tobytes()
    V_bytes = V.astype("<f4").tobytes()
    bias_bytes = np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_bytes + V_bytes + bias_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;
    const float bias = V[(long)d * 256 * K];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float linear = bias;
        for (int j = 0; j < d; j++) {
            linear += w[(long)j * 256 + xi[j]];
        }

        // Interaction part
        for (int f = 0; f < K; f++) {
            sum_v[f] = 0.0f;
            sum_v_sq[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = v[f];
                sum_v[f] += val;
                sum_v_sq[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += sum_v[f] * sum_v[f] - sum_v_sq[f];
        }
        interaction *= 0.5f;

        float score = linear + interaction;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```