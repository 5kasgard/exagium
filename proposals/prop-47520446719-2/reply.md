```hypothesis
Family: label-fm (Factorization Machine with per-class latent vectors).
Why: Adult has 14 features (mix of ordinal/categorical) with pairwise interactions known to boost accuracy; FM captures these in O(k) time with tiny weights (k=4). It should beat label-linear's 0.8524 while staying near its speed (719 Ir/item).
Failure signal: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on last 20% of train.in (tuning split)
K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 20

MAGIC = 0x464D31  # "FM1"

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
    # Parameters: w0[C], w[d,256,C], v[C,d,256,K]
    w0 = np.zeros(C, np.float32)
    w  = np.zeros((d, 256, C), np.float32)
    v  = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w,  v_w  = np.zeros_like(w),  np.zeros_like(w)
    m_v,  v_v  = np.zeros_like(v),  np.zeros_like(v)
    t = 0

    # Precompute one-hot indices for speed
    idx = X  # (n, d) uint8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = idx[batch_idx]          # (b, d)
            yb = y[batch_idx]            # (b,)

            # Forward
            # Linear part
            lin = w0 + np.sum(w[np.arange(d), xb.T, :], axis=0)  # (b, C)
            # Interaction part per class
            inter = np.zeros((len(yb), C), np.float32)
            for c in range(C):
                V = v[c, np.arange(d), xb.T, :]   # (d, b, K)
                sum_v = V.sum(axis=0)             # (b, K)
                sum_v2 = (V**2).sum(axis=0)       # (b, K)
                inter[:, c] = 0.5 * np.sum(sum_v**2 - sum_v2, axis=1)
            logits = lin + inter                  # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)         # (b, C)

            # Gradients
            # w0
            gw0 = grad_logits.sum(axis=0) + L2 * w0
            # w
            gw = np.zeros_like(w)
            for j in range(d):
                gw[j, xb[:, j], :] += grad_logits
            gw += L2 * w
            # v
            gv = np.zeros_like(v)
            for c in range(C):
                V = v[c, np.arange(d), xb.T, :]          # (d, b, K)
                sum_v = V.sum(axis=0)                    # (b, K)
                # d(inter)/dV = (sum_v - V) * grad_logits[:,c][:,None,None]? Wait shape
                # For each sample, feature, latent: grad = grad_logits[b,c] * (sum_v[b] - V[j,b])
                # Vectorized:
                g = grad_logits[:, c]                    # (b,)
                # sum_v shape (b,K), V shape (d,b,K)
                # We need to add g[b] * (sum_v[b] - V[j,b]) to gv[c,j,xb[b,j]]
                # Loop over features for simplicity (d=14 small)
                for j in range(d):
                    val = xb[:, j]                       # (b,)
                    # For each sample b, accumulate into gv[c, j, val[b]]
                    diff = (sum_v - V[j]) * g[:, None]   # (b, K)
                    np.add.at(gv[c, j], val, diff)
            gv += L2 * v

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= LR * (m_v / (1 - beta1**t)) / (np.sqrt(v_v / (1 - beta2**t)) + eps)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w  = w0 + C;
    const float *v  = w  + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_v  = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = w0[c];
        for (int j = 0; j < d; j++) {
            const float *wj = w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += wj[c];
        }

        // Interaction part per class
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, K * sizeof(float));
            memset(sum_v2, 0, K * sizeof(float));
            const float *vc = v + ((long)c * d * 256 * K);
            for (int j = 0; j < d; j++) {
                const float *vj = vc + ((long)j * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float val = vj[f];
                    sum_v[f]  += val;
                    sum_v2[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_v2[f];
            logits[c] += 0.5f * inter;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```