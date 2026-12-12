```hypothesis
We propose label-fm, a factorization machine with shared embeddings across classes. It captures pairwise feature interactions efficiently via the sum-of-embeddings trick (O(d·K) per example), which should improve accuracy over linear models on tabular data with mixed categorical/ordinal features. If dev accuracy does not exceed label-linear (0.8524) or inference cost is significantly higher, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on the tuning split: last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 30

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.zeros(C, dtype=np.float32)
    w = np.zeros((C, d, 256), dtype=np.float32)          # linear weights per class, feature, value
    v = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)  # embeddings

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward
            # Linear part
            lin = w0.copy() + np.sum(w[:, np.arange(d), xb.T], axis=2).T   # (b, C)

            # Interaction part (shared embeddings)
            sum_v = np.zeros((b, K), dtype=np.float32)
            sum_v2 = np.zeros((b, K), dtype=np.float32)
            for f in range(d):
                vf = v[f, xb[:, f]]          # (b, K)
                sum_v += vf
                sum_v2 += vf * vf
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)   # (b,)

            logits = lin + inter[:, None]    # (b, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = probs.astype(np.float32) / b   # (b, C)

            # Gradients
            # w0
            gw0 = grad_logits.sum(axis=0)
            # w
            gw = np.zeros_like(w)
            for c in range(C):
                for f in range(d):
                    np.add.at(gw[c, f], xb[:, f], grad_logits[:, c])
            # v
            dL_dI = grad_logits.sum(axis=1)   # (b,)
            gv = np.zeros_like(v)
            for f in range(d):
                vf = v[f, xb[:, f]]           # (b, K)
                # grad for each embedding vector: dL_dI[:,None] * (sum_v - vf)
                gv_f = dL_dI[:, None] * (sum_v - vf)
                np.add.at(gv[f], xb[:, f], gv_f)

            # L2 regularization
            gw0 += L2 * w0
            gw += L2 * w
            gv += L2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= LR * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    # Write weights.bin
    # Magic: 0x464D3132 ("FM12")
    # Header: magic, d, K, C (int32)
    # w0: C floats
    # w: C * d * 256 floats (class-major, then feature, then value)
    # v: d * 256 * K floats (feature-major, then value, then dim)
    out = struct.pack("<4i", 0x464D3132, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *v = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        logits[0] = w0[0]; logits[1] = w0[1];
        for (int f = 0; f < d; f++) {
            int val = xi[f];
            logits[0] += w[((long)0 * d + f) * 256 + val];
            logits[1] += w[((long)1 * d + f) * 256 + val];
        }

        // Interaction part (shared embeddings)
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
        for (int f = 0; f < d; f++) {
            int val = xi[f];
            const float *vf = v + ((long)f * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vfk = vf[kk];
                sum_v[kk] += vfk;
                sum_v2[kk] += vfk * vfk;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        inter *= 0.5f;

        logits[0] += inter;
        logits[1] += inter;

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```