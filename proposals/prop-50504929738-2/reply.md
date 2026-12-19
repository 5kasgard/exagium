```hypothesis
Family: label-cnn1d – a tiny 1D CNN on per-position normalized scalars.
Why: Anomalies (spike, level shift, frequency change) are local or global temporal patterns; a 1D conv with width-3 filters captures these better than a linear model on one-hot bytes. The model has ~200 parameters (K=16 filters), so inference is ~10× cheaper than label-linear’s 16k lookup tables. Training uses Adam on normalized inputs (mean/std per position).
Failure signal: dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (chosen on last 20% of train.in)
K = 16          # number of filters
EPOCHS = 50
BATCH = 64
LR = 1e-3
WD = 1e-4
SEED = 1

MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position mean/std on all training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    Xn = (X.astype(np.float32) - mu) / sd   # (n, 64)

    # parameters
    W = rng.normal(0, math.sqrt(2.0/3), (K, 3)).astype(np.float32)  # conv weights
    b = np.zeros(K, np.float32)                                        # conv bias
    V = rng.normal(0, math.sqrt(2.0/K), (K, C)).astype(np.float32)   # linear weights
    c = np.zeros(C, np.float32)                                        # linear bias

    params = [W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, 64)
            yy = y[idx]          # (B,)

            # forward: conv1d with padding=1 (output length 64)
            B = x.shape[0]
            # pad with zeros
            xp = np.pad(x, ((0,0),(1,1)), mode='constant')   # (B, 66)
            # conv: for each filter k, sum over 3 weights
            h = np.zeros((B, 64, K), np.float32)
            for k in range(K):
                h[:,:,k] = (xp[:,0:64] * W[k,0] +
                            xp[:,1:65] * W[k,1] +
                            xp[:,2:66] * W[k,2]) + b[k]
            h = np.maximum(h, 0)   # ReLU

            # global average pooling
            pooled = h.mean(axis=1)   # (B, K)

            # linear
            logits = pooled @ V + c   # (B, C)

            # softmax + cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            # backward
            grad_V = pooled.T @ grad_logits + WD * V
            grad_c = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ V.T   # (B, K)
            grad_h = grad_pooled[:, None, :] / 64.0   # (B, 1, K)
            grad_h = np.repeat(grad_h, 64, axis=1)  # (B, 64, K)
            grad_h[h == 0] = 0.0   # ReLU mask

            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(b)
            for k in range(K):
                grad_W[k,0] = (xp[:,0:64] * grad_h[:,:,k]).sum()
                grad_W[k,1] = (xp[:,1:65] * grad_h[:,:,k]).sum()
                grad_W[k,2] = (xp[:,2:66] * grad_h[:,:,k]).sum()
                grad_b[k] = grad_h[:,:,k].sum()
            grad_W += WD * W

            grads = [grad_W, grad_b, grad_V, grad_c]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # layout: magic, d, K, C; mu[d], sd[d]; W[K,3], b[K]; V[K,C], c[C]
    header = struct.pack("<4i", MAGIC, d, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            W.tobytes() + b.tobytes() +
            V.tobytes() + c.tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L*(2*d + K*3 + K + K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W  = sd + d;                 // [K,3]
    const float *b  = W + K*3;
    const float *V  = b + K;                  // [K,C]
    const float *c  = V + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(64 * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=1
        for (int t = 0; t < 64; t++) {
            float x0 = (t-1 >= 0) ? xn[t-1] : 0.0f;
            float x1 = xn[t];
            float x2 = (t+1 < d) ? xn[t+1] : 0.0f;
            for (int f = 0; f < K; f++) {
                float val = x0 * W[f*3+0] + x1 * W[f*3+1] + x2 * W[f*3+2] + b[f];
                h[t*K + f] = val > 0 ? val : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += h[t*K + f];
            pooled[f] = sum / 64.0f;
        }

        // linear
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int f = 0; f < K; f++) sum += pooled[f] * V[f*C + cl];
            logits[cl] = sum;
        }

        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```